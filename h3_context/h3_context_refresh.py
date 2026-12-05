# Ported into SmartTools from ComfyUI-H3-LatentAnchor; supporting code is local.
"""H3 context refresh (latent space, no VAE round trip).

  H3 Extract Context Tail   previous clip -> its last `context_length` frames as a
                            standalone AV latent: video marked for refining
                            (mask 1), audio protected (mask 0)
  (your sampler: BasicGuider with Reference to Video conditioning, BasicScheduler
   at partial denoise, SamplerCustomAdvanced)
  H3 Insert Context Tail    writes the refined video back into the previous
                            clip's latent; audio and earlier tokens untouched

Wire Insert's output into GeneratedAVMaskedContext.source_latent.
"""

import logging

import torch

from .h3_tail_common import _split, _rebuild, OUTPUT_FORMATS, SPATIAL_FACTOR
from .h3_context_tail import tail_range

_LOG = logging.getLogger("h3_context_refresh")

FPS = 24.0
AUDIO_HZ = 40.0


def _nested(tensors):
    import comfy.nested_tensor
    return comfy.nested_tensor.NestedTensor(tuple(tensors))


def _frames_for_tokens(t):
    return 17 * ((t - 2) // 5) + 5


def _token_lengths(n):
    """Frames covered by each token of a chunk-aligned run of n tokens (1,4,4,4,4 per chunk)."""
    return [1 if t % 5 == 0 else 4 for t in range(n)]


def refresh_mask_values(steps, keep_exact_tokens, ramp_tokens):
    """Per-token mask for the tail, oldest -> seam: 1 (full refresh), half-cosine ramp down,
    then 0 for the last keep_exact_tokens (left exactly as they are)."""
    keep = max(0, min(int(keep_exact_tokens), steps))
    ramp = max(0, min(int(ramp_tokens), steps - keep))
    vals = torch.ones(steps, dtype=torch.float32)
    if ramp:
        i = torch.arange(1, ramp + 1, dtype=torch.float32)
        vals[steps - keep - ramp:steps - keep] = 0.5 + 0.5 * torch.cos(torch.pi * i / (ramp + 1))
    if keep:
        vals[steps - keep:] = 0.0
    return vals


def exact_seam_frames(steps, keep_exact_tokens):
    keep = max(0, min(int(keep_exact_tokens), steps))
    return sum(_token_lengths(steps)[steps - keep:]) if keep else 0


class SmartH3ExtractContextTail:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_latent": ("LATENT", {"tooltip": "Previous clip (Load Latent or sampler output)."}),
            "context_length": ("INT", {"default": 39, "min": 5, "max": 9999,
                                       "tooltip": "Match GeneratedAVMaskedContext.context_length (snaps to 5 + 17k)."}),
            "keep_exact_tokens": ("INT", {"default": 2, "min": 0, "max": 64,
                                          "tooltip": "Context tokens nearest the seam left untouched by the refresh. "
                                                     "Set the streaming node's video_overlap_frames to the "
                                                     "'overlap_frames' output so the join only cross-fades identical "
                                                     "frames (no ghosting). 2 tokens = 5 frames."}),
            "ramp_tokens": ("INT", {"default": 3, "min": 0, "max": 64,
                                    "tooltip": "Tokens before the exact ones over which the refresh fades from full "
                                               "to none, so refreshed and untouched context blend smoothly."}),
        }}

    RETURN_TYPES = ("LATENT", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("latent", "width", "height", "length", "overlap_frames", "info")
    FUNCTION = "extract"
    CATEGORY = "slikvik/H3"
    DESCRIPTION = ("Cut the context tail of an H3 clip into a standalone AV latent for a refine pass: "
                   "video will be re-sampled, audio is protected. width/height/length feed the "
                   "Reference to Video conditioning node.")

    def extract(self, source_latent, context_length=39, keep_exact_tokens=2, ramp_tokens=3):
        video, parts, _ = _split(source_latent)
        audio = parts[1]
        start, steps, frames = tail_range(video, context_length)
        n_frames = frames if frames is not None else _frames_for_tokens(steps)
        audio_steps = int(round(n_frames / FPS * AUDIO_HZ))
        if int(audio.shape[-1]) < audio_steps:
            raise ValueError("h3_extract_context_tail: source audio has %d steps, the %d-frame tail needs %d"
                             % (int(audio.shape[-1]), n_frames, audio_steps))
        v_tail = video[:, :, start:].clone()
        a_tail = audio[..., -audio_steps:].clone()
        vals = refresh_mask_values(steps, keep_exact_tokens, ramp_tokens)
        v_mask = vals.view(1, 1, -1, 1, 1).expand((1, 1) + tuple(v_tail.shape[2:])).contiguous()
        overlap = exact_seam_frames(steps, keep_exact_tokens)
        a_mask = torch.zeros((1, 1) + tuple(a_tail.shape[2:]), dtype=torch.float32)
        out = {"samples": _nested((v_tail, a_tail)), "noise_mask": _nested((v_mask, a_mask))}
        w, h = int(video.shape[4]) * SPATIAL_FACTOR, int(video.shape[3]) * SPATIAL_FACTOR
        info = ("h3_extract_context_tail: %d frames (%dx%d), last %d of %d video tokens, %d audio steps "
                "(protected)\n  refresh strength per token (oldest -> seam): %s\n  last %d frames untouched -> "
                "set the streaming node's video_overlap_frames to %d"
                % (n_frames, w, h, steps, int(video.shape[2]), audio_steps,
                   " ".join("%.2f" % v for v in vals.tolist()), overlap, overlap))
        _LOG.info(info)
        return (out, w, h, n_frames, overlap, info)


class SmartH3InsertContextTail:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_latent": ("LATENT", {"tooltip": "The same previous-clip latent that went into Extract."}),
            "refined_latent": ("LATENT", {"tooltip": "Sampler output of the refine pass."}),
            "context_length": ("INT", {"default": 39, "min": 5, "max": 9999,
                                       "tooltip": "Same value as H3 Extract Context Tail."}),
            "output_format": (OUTPUT_FORMATS, {"default": "same_as_input"}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    FUNCTION = "insert"
    CATEGORY = "slikvik/H3"
    DESCRIPTION = ("Write a refined context tail back into the previous clip's H3 latent. Earlier tokens "
                   "and the audio are untouched.")

    def insert(self, source_latent, refined_latent, context_length=39, output_format="same_as_input"):
        video, parts, kind = _split(source_latent)
        start, steps, _ = tail_range(video, context_length)
        orig = video[:, :, start:]
        refined, r_parts, _ = _split(refined_latent)
        if tuple(refined.shape[1:]) != tuple(orig.shape[1:]):
            raise ValueError("h3_insert_context_tail: refined video %s does not match the source tail %s "
                             "(same context_length on Extract and Insert? same source latent?)"
                             % (tuple(refined.shape), tuple(orig.shape)))
        refined = refined.to(device=video.device, dtype=video.dtype)

        o, r = orig.to(torch.float64), refined.to(torch.float64)
        sd = o.std(dim=(0, 2, 3, 4)).clamp(min=1e-6)
        per_ch = (r - o).abs().mean(dim=(0, 2, 3, 4)) / sd
        rel_rms = float((r - o).pow(2).mean().sqrt() / o.std().clamp(min=1e-6))
        per_token = ((r - o).pow(2).mean(dim=(0, 1, 3, 4)).sqrt() / o.std().clamp(min=1e-6)).tolist()

        lines = ["H3 insert context tail (last %d of %d video tokens)" % (steps, int(video.shape[2])),
                 "  change from original: %.3f RMS (in std units), mean per-channel %.3f, largest channel "
                 "%d at %.3f" % (rel_rms, float(per_ch.mean()), int(per_ch.argmax()), float(per_ch.max())),
                 "  per token (oldest -> seam): %s" % " ".join("%.2f" % v for v in per_token)]
        audio_src = parts[1]
        if len(r_parts) > 1 and tuple(r_parts[1].shape[2:]) and int(r_parts[1].shape[-1]) <= int(audio_src.shape[-1]):
            a_tail = audio_src[..., -int(r_parts[1].shape[-1]):]
            if tuple(a_tail.shape) == tuple(r_parts[1].shape):
                lines.append("  audio in refine output vs original: max diff %.2e (0 = protected as intended; "
                             "the original audio is kept either way)"
                             % float((r_parts[1].to(a_tail.device, torch.float64) - a_tail.to(torch.float64)).abs().max()))
        exact_tail = 0
        for v in reversed(per_token):
            if v > 1e-6:
                break
            exact_tail += 1
        lines.append("  seam: last %d token(s) unchanged (%d frames identical to the previous clip)"
                     % (exact_tail, exact_seam_frames(steps, exact_tail)))
        if rel_rms < 1e-6:
            lines.append("  note: no change -- was the sampler's denoise 0, or is the refine pass bypassed?")

        new_video = torch.cat((video[:, :, :start], refined), dim=2)
        parts = [new_video.reshape(parts[0].shape)] + list(parts[1:])
        out = _rebuild(source_latent, parts, kind, output_format)
        out.pop("noise_mask", None)
        report = "\n".join(lines)
        _LOG.info(report)
        return (out, report)
