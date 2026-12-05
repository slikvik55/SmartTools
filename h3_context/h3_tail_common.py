# Ported into SmartTools from ComfyUI-H3-LatentAnchor; supporting code is local.
"""Shared helpers for the H3 context-tail nodes: AV latent I/O, VAE decode/encode,
and sRGB <-> CIELAB colour matching."""

import logging

import torch

_LOG = logging.getLogger("h3_context_tail")

METHODS = ["lab_mean_std", "lab_histogram"]
SPATIAL_FACTOR = 16     # H3 video VAE: 16x spatial compression
REF_REGIONS = ["tail", "whole_clip"]
OUTPUT_FORMATS = ["same_as_input", "av_latent", "list"]
_CHUNK = 8              # frames per colour-transform chunk (memory)
_STAT_SAMPLES = 2_000_000
_HIST_LEVELS = 1025


# ---------------------------------------------------------------- latent io (same contract as the stats anchor)

def _split(latent):
    samples = latent["samples"]
    if hasattr(samples, "unbind") and getattr(samples, "is_nested", False):
        parts, kind = list(samples.unbind()), "nested"
    elif isinstance(samples, (list, tuple)):
        parts, kind = list(samples), "list"
    else:
        raise ValueError("h3_context_tail: expected an H3 AV latent (video+audio), got %s"
                         % type(samples).__name__)
    if len(parts) < 2:
        raise ValueError("h3_context_tail: latent has no audio stream")
    video = parts[0]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if video.ndim != 5:
        raise ValueError("h3_context_tail: video latent must be [B,C,T,H,W], got %s"
                         % (tuple(video.shape),))
    return video, parts, kind


def _rebuild(latent, parts, kind, output_format):
    if output_format == "av_latent":
        kind = "nested"
    elif output_format == "list":
        kind = "list"
    out = latent.copy()
    if kind == "nested":
        import comfy.nested_tensor
        out["samples"] = comfy.nested_tensor.NestedTensor(parts)
    else:
        out["samples"] = list(parts)
    return out


def context_video_steps(context_length):
    n = max(5, int(context_length))
    k = (n - 5) // 17
    return 5 + 17 * k, 2 + 5 * k


# ---------------------------------------------------------------- vae helpers

def _decode(vae, video_latent):
    images = vae.decode(video_latent)
    if images.ndim == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images[..., :3].to(torch.float32)


def _encode(vae, frames):
    enc = vae.encode(frames)
    if enc.ndim == 4:
        enc = enc.unsqueeze(0)
    if enc.ndim != 5:
        raise ValueError("h3_context_tail: video VAE returned %s, expected [B,C,T,H,W]"
                         % (tuple(enc.shape),))
    return enc


# ---------------------------------------------------------------- colour (sRGB D65 <-> CIELAB)

_M_RGB2XYZ = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                           [0.2126729, 0.7151522, 0.0721750],
                           [0.0193339, 0.1191920, 0.9503041]], dtype=torch.float64)
_M_XYZ2RGB = torch.linalg.inv(_M_RGB2XYZ)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64)
_EPS, _KAPPA = 216.0 / 24389.0, 24389.0 / 27.0


def rgb_to_lab(rgb, dtype=torch.float64):
    x = rgb.to(dtype).clamp(0, 1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).pow(2.4))
    xyz = (lin @ _M_RGB2XYZ.T.to(lin.device, dtype)) / _WHITE.to(lin.device, dtype)
    f = torch.where(xyz > _EPS, xyz.clamp(min=1e-12).pow(1.0 / 3.0), (_KAPPA * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack((L, a, b), dim=-1)


def lab_to_rgb(lab, dtype=torch.float64):
    lab = lab.to(dtype)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = torch.stack((fx, fy, fz), dim=-1)
    xyz = torch.where(f.pow(3) > _EPS, f.pow(3), (116.0 * f - 16.0) / _KAPPA) * _WHITE.to(lab.device, dtype)
    lin = (xyz @ _M_XYZ2RGB.T.to(lab.device, dtype)).clamp(min=0)
    rgb = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp(min=1e-12).pow(1.0 / 2.4) - 0.055)
    return rgb.clamp(0, 1)


def _lab_samples(frames):
    """LAB values [N,3] from frames [F,H,W,3], subsampled for statistics."""
    flat = frames.reshape(-1, 3)
    step = max(1, flat.shape[0] // _STAT_SAMPLES)
    return rgb_to_lab(flat[::step])


def lab_stats(frames):
    s = _lab_samples(frames)
    return s.mean(dim=0), s.std(dim=0, unbiased=False)


def _quantiles(samples, levels):
    q = torch.linspace(0, 1, levels, dtype=torch.float64, device=samples.device)
    return torch.quantile(samples.T.contiguous(), q, dim=1).T  # [3, levels]


def _interp(x, xp, fp):
    """Piecewise-linear interpolation of x on (xp increasing, fp), per channel. x [N], xp/fp [L]."""
    idx = torch.searchsorted(xp.contiguous(), x.contiguous()).clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    y0, y1 = fp[idx - 1], fp[idx]
    w = ((x - x0) / (x1 - x0).clamp(min=1e-9)).clamp(0, 1)
    return y0 + w * (y1 - y0)


def _compute_device():
    try:
        import comfy.model_management
        return comfy.model_management.get_torch_device()
    except Exception:
        return torch.device("cpu")


def colour_match(frames, ref_frames, method, strength, max_shift, device=None):
    """Return frames [F,H,W,3] with LAB statistics moved toward ref_frames."""
    device = device or torch.device("cpu")
    src_s = _lab_samples(frames.to(device))
    ref_s = _lab_samples(ref_frames.to(device))
    if method == "lab_mean_std":
        mu_s, sd_s = src_s.mean(0), src_s.std(0, unbiased=False)
        mu_r, sd_r = ref_s.mean(0), ref_s.std(0, unbiased=False)
        scale = (sd_r / sd_s.clamp(min=1e-6)).float()
        mu_s, mu_r = mu_s.float(), mu_r.float()

        def target(lab):
            return (lab - mu_s) * scale + mu_r
    elif method == "lab_histogram":
        levels = min(_HIST_LEVELS, src_s.shape[0], ref_s.shape[0])
        qs = _quantiles(src_s, levels)
        qr = _quantiles(ref_s, levels)
        # make source quantiles strictly increasing so the mapping is well defined
        qs = (qs + torch.arange(levels, dtype=qs.dtype, device=qs.device) * 1e-6).float()
        qr = qr.float()

        def target(lab):
            flat = lab.reshape(-1, 3)
            out = torch.stack([_interp(flat[:, c], qs[c], qr[c]) for c in range(3)], dim=-1)
            return out.reshape(lab.shape)
    else:
        raise ValueError("h3_context_tail: unknown method %r" % method)

    out = torch.empty_like(frames)
    for i in range(0, frames.shape[0], _CHUNK):
        lab = rgb_to_lab(frames[i:i + _CHUNK].to(device), torch.float32)
        delta = (target(lab) - lab) * float(strength)
        if max_shift > 0:
            delta = delta.clamp(-max_shift, max_shift)
        out[i:i + _CHUNK] = lab_to_rgb(lab + delta, torch.float32).to(out.device, frames.dtype)
    return out


def _fmt_stats(label, mu, sd):
    return "  %-10s L %6.2f (sd %5.2f)   a %+6.2f (sd %5.2f)   b %+6.2f (sd %5.2f)" % (
        label, float(mu[0]), float(sd[0]), float(mu[1]), float(sd[1]), float(mu[2]), float(sd[2]))


def _de(mu1, mu2):
    return float((mu1 - mu2).pow(2).sum().sqrt())
