"""Numerical kernels from KadoBOT/ComfyUI-H3-Continuity-Studio, protection.py.
Pinned revision: 97ef60de374eee5f9228b93e421b47ee289ff408.
SmartTools calls the same-shot, carried-prefix path.

MIT License

Copyright (c) 2026 H3 Continuity contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math

import torch
import torch.nn.functional as F

TAIL_ANCHOR_TOKENS = 12
CARRIED_TAIL_TOKENS = 5
SEAM_FEATHER_TOKENS = 8
SEAM_RAMP_TOKENS = 2
ROOT_PULL_MAX_STD = 0.25
MEAN_TAIL_FLOOR = 0.85
PHASE1_STD_HEADROOM = 1.15


def _split_hf(z):
    """3x3 replicate-padded spatial high-pass decomposition for [B, C, T, H, W] float32 tensors."""
    b, c, t, h, w = z.shape
    flat = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    low = F.avg_pool2d(F.pad(flat, (1, 1, 1, 1), mode='replicate'), kernel_size=3, stride=1, padding=0)
    low = low.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return low, z - low


def _tensor_stats(z):
    mean = z.mean(dim=(2, 3, 4), keepdim=True)
    std = z.std(dim=(2, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-5)
    _, high = _split_hf(z)
    hf_rms = high.pow(2).mean(dim=(2, 3, 4), keepdim=True).sqrt().clamp_min(1e-5)
    return mean, std, hf_rms


def compute_phase_stats(video, abs_offset=0):
    """Compute separate phase-0 (t%5==0, 1-frame) and phase-1 (t%5!=0, 4-frame) channel stats."""
    z = video.float()
    t = z.shape[2]
    p0 = [k for k in range(t) if (abs_offset + k) % 5 == 0]
    p1 = [k for k in range(t) if (abs_offset + k) % 5 != 0]
    all_stats = _tensor_stats(z)
    return {
        0: _tensor_stats(z[:, :, p0]) if p0 else all_stats,
        1: _tensor_stats(z[:, :, p1]) if p1 else all_stats,
        'all': all_stats,
    }


def compute_carried_tail_stats(carried_video):
    """Phase-0 / phase-1 stats at the immediate exit of `carried_video` ([B, C, T_ctx, H, W]).

    Uses the final token of each phase within the trailing 5-token cycle (`CARRIED_TAIL_TOKENS`) so
    opening generated token `ctx_tok` meets the exact exit luminance/exposure of the previous clip.
    """
    z = carried_video[:1].float()
    t = z.shape[2]
    start = max(0, t - CARRIED_TAIL_TOKENS)
    tail = z[:, :, start:]
    t_tail = tail.shape[2]
    p0 = [k for k in range(t_tail) if (start + k) % 5 == 0]
    p1 = [k for k in range(t_tail) if (start + k) % 5 != 0]
    last_stats = _tensor_stats(tail[:, :, -1:])
    return {
        0: _tensor_stats(tail[:, :, p0[-1:]]) if p0 else last_stats,
        1: _tensor_stats(tail[:, :, p1[-1:]]) if p1 else last_stats,
        'all': _tensor_stats(tail),
    }


def _stats_on_device(stats, device, cache):
    key = str(device)
    if key not in cache:
        cache[key] = {
            p: tuple(t.to(device=device, dtype=torch.float32) for t in vals)
            for p, vals in stats.items()
        }
    return cache[key]


def _smooth_temporal_mean(tok_mean):
    """3-tap [0.25, 0.50, 0.25] replicate-padded temporal smoothing on [B, C, T, 1, 1] token means."""
    if tok_mean.shape[2] <= 1:
        return tok_mean
    flat = tok_mean.squeeze(-1).squeeze(-1)
    padded = F.pad(flat, (1, 1), mode='replicate')
    smoothed = 0.25 * padded[:, :, :-2] + 0.50 * padded[:, :, 1:-1] + 0.25 * padded[:, :, 2:]
    return smoothed.unsqueeze(-1).unsqueeze(-1)


def _soft_clamp_delta(delta, cap):
    """Smoothly bound |delta| to `cap` via cap * tanh(delta / cap)."""
    cap = cap.clamp_min(1e-5)
    return cap * torch.tanh(delta / cap)


def _stabilize_video(video, stats, *, abs_offset=0, strength=1.0, match_mean=True,
                     mean_strength=None, tail_stats=None, same_shot=True,
                     seam_feather=0, seam_ramp=0, end_ramp=0,
                     local_mean=False, phase1_std_headroom=1.0):
    """Phase-aware per-channel upper-clamped std, seam-feathered mean alignment, and 3x3 HF damping."""
    orig_dtype = video.dtype
    z = video.float()
    t = z.shape[2]
    detail_w = float(strength)
    mean_w = detail_w if mean_strength is None else float(mean_strength)
    if detail_w <= 0.0 and (not match_mean or mean_w <= 0.0):
        return video
    p0 = [k for k in range(t) if (abs_offset + k) % 5 == 0]
    p1 = [k for k in range(t) if (abs_offset + k) % 5 != 0]
    out = z.clone()

    for phase, idx in ((0, p0), (1, p1)):
        if not idx:
            continue
        anc_mean, anc_std, anc_hf = stats[phase]
        cur = z[:, :, idx]
        if local_mean:
            tok_mean = cur.mean(dim=(3, 4), keepdim=True)
            cur_mean = _smooth_temporal_mean(tok_mean) if (phase == 1 and cur.shape[2] >= 2) else tok_mean
        else:
            cur_mean = cur.mean(dim=(2, 3, 4), keepdim=True)
        centered = cur - cur_mean
        cur_std = centered.std(dim=(2, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-5)
        std_cap = anc_std * (float(phase1_std_headroom) if phase == 1 else 1.0)
        target_std = torch.minimum(cur_std, std_cap)
        std_aligned = centered * (target_std / cur_std)

        low, high = _split_hf(std_aligned)
        cur_hf = high.pow(2).mean(dim=(2, 3, 4), keepdim=True).sqrt().clamp_min(1e-5)
        hf_scale = torch.clamp(anc_hf / cur_hf, max=1.0)
        # Cancel replicate-padding boundary bias so HF damping preserves exact spatial mean.
        detail_aligned = low + high * hf_scale - (hf_scale - 1.0) * high.mean(dim=(3, 4), keepdim=True)

        idx_t = torch.tensor(idx, device=z.device, dtype=torch.float32).view(1, 1, -1, 1, 1)
        detail_ramp = torch.ones_like(idx_t)
        if seam_ramp > 0:
            detail_ramp = torch.minimum(detail_ramp, ((idx_t + 1.0) / float(seam_ramp + 1)).clamp(0.0, 1.0))
        end_fade = torch.ones_like(idx_t)
        if end_ramp > 0:
            dist_end = float(t - 1) - idx_t
            end_fade = ((dist_end + 1.0) / float(end_ramp + 1)).clamp(0.0, 1.0)
            detail_ramp = torch.minimum(detail_ramp, end_fade)

        centered_out = centered + (detail_w * detail_ramp) * (detail_aligned - centered)

        if match_mean and mean_w > 0.0:
            if tail_stats is not None:
                tail_mean = tail_stats[phase][0]
                if same_shot:
                    cap = anc_std * ROOT_PULL_MAX_STD
                    far_mean = tail_mean + _soft_clamp_delta(anc_mean - tail_mean, cap)
                    if seam_feather > 0:
                        frac = (idx_t / float(seam_feather)).clamp(0.0, 1.0)
                        alpha = 0.5 * (1.0 - torch.cos(math.pi * frac))
                        target_mean = tail_mean + alpha * (far_mean - tail_mean)
                    else:
                        target_mean = far_mean
                else:
                    # Post-cut continuation: anchor mean strictly to carried tail; root owns std/HF only.
                    target_mean = tail_mean
                # target_mean already matches tail_mean at idx=0 and feathers smoothly; only fade near a frozen ending.
                mean_ramp = end_fade
            else:
                target_mean = anc_mean
                mean_ramp = detail_ramp
            mean_out = cur_mean + (mean_w * mean_ramp) * (target_mean - cur_mean)
        else:
            mean_out = cur_mean

        out[:, :, idx] = centered_out + mean_out

    return out.to(dtype=orig_dtype)


def _schedule_weight(strength, u):
    """Hold full detail/std stabilization through u=0.75 progress, tapering smoothly to 0.5*strength at u=1.0."""
    if strength <= 0:
        return 0.0
    if u <= 0.75:
        return float(strength)
    frac = min(1.0, max(0.0, (u - 0.75) / 0.25))
    return float(strength) * (1.0 - 0.5 * frac)


def _mean_schedule_weight(strength, u):
    """Hold full mean stabilization through u=0.75, tapering only to MEAN_TAIL_FLOOR*strength at u=1.0."""
    if strength <= 0:
        return 0.0
    if u <= 0.75:
        return float(strength)
    frac = min(1.0, max(0.0, (u - 0.75) / 0.25))
    return float(strength) * (1.0 - (1.0 - MEAN_TAIL_FLOOR) * frac)


def _schedule_weights(strength, u):
    """Return (mean_weight, detail_weight) at normalized progress u in [0, 1]."""
    return _mean_schedule_weight(strength, u), _schedule_weight(strength, u)
