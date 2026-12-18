# Ported into SmartTools from ComfyUI-H3-LatentAnchor; supporting code is local.
# This file contains code ported from ComfyUI-H3-Motion-Context-MultiRef
# (https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef), itself a modified
# version of ComfyUI-H3-Motion-Context by NikoDemon80.
# Copyright (C) 2026 NikoDemon80 and contributors. Licensed under the GNU General Public
# License v3.0 (see LICENSE-GPL-3.0 in this folder).
#
# MODIFIED: extracted into a self-contained module (H3 Generated AV Masked Context and shared helpers). Only the code these nodes
# need was kept; imports between the original pack's files were replaced with imports
# from this pack's own modules.

import gc
import json
import logging
import os
import shutil
import subprocess
from fractions import Fraction
import numpy as np
import torch
import comfy.nested_tensor
import comfy.utils
try:
    import torchaudio
except ImportError:
    torchaudio = None
from .h3_mc_timing import largest_h3_video_run, is_exact_av_boundary, sample_boundary_from_frames

_LOG = logging.getLogger("h3_motion_context.masked_extension")


FPS = 24.0


AUDIO_HZ = 40.0


FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def _pixel_frames(latent_t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(int(latent_t)))


def _streams_from_latent(latent):
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(
            "h3_masked_extension: expected a MiniMax H3 AV latent, got %r"
            % type(samples)
        )
    if len(parts) < 2:
        raise ValueError(
            "h3_masked_extension: expected joint H3 video+audio latent streams"
        )
    video, audio = parts[0], parts[1]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    if video.ndim != 5:
        raise ValueError(
            "h3_masked_extension: video latent must be [B,C,T,H,W], got %s"
            % (tuple(video.shape),)
        )
    if audio.ndim != 4:
        raise ValueError(
            "h3_masked_extension: audio latent must be [B,C,2,T], got %s"
            % (tuple(audio.shape),)
        )
    return video, audio


def _resize_images(images, width, height, crop, chunk=32):
    """Resize a video batch without asking common_upscale to hold it all at once."""
    if int(images.shape[0]) <= chunk:
        x = images[..., :3].movedim(-1, 1)
        x = comfy.utils.common_upscale(x, width, height, "lanczos", crop)
        return x.movedim(1, -1)
    out = []
    for start in range(0, int(images.shape[0]), chunk):
        part = images[start : start + chunk, ..., :3].movedim(-1, 1)
        part = comfy.utils.common_upscale(part, width, height, "lanczos", crop)
        out.append(part.movedim(1, -1))
    return torch.cat(out, dim=0)


def _cfr_index_map(frame_count, source_fps, device, target_fps=FPS):
    """Map a CFR source onto target-fps frame centers without touching pixels."""
    source_fps = float(source_fps)
    if source_fps <= 0.0:
        raise ValueError("h3_masked_extension: source_fps must be > 0")
    n = int(frame_count)
    if n < 1:
        raise ValueError("h3_masked_extension: source video has no frames")
    out_n = max(1, int(round(n * float(target_fps) / source_fps)))
    if out_n == n and abs(source_fps - target_fps) < 1e-6:
        return torch.arange(n, device=device, dtype=torch.long)
    i = torch.arange(out_n, device=device, dtype=torch.float64)
    t = (i + 0.5) / float(target_fps)
    src = torch.round(t * source_fps - 0.5).to(torch.long)
    return src.clamp_(0, n - 1)


def _stereo_first_batch(waveform, label):
    if getattr(waveform, "ndim", 0) != 3:
        raise ValueError(
            "h3_masked_extension: %s waveform must be [B,C,L], got %s"
            % (label, tuple(getattr(waveform, "shape", ())))
        )
    waveform = waveform[:1]
    channels = int(waveform.shape[1])
    if channels == 1:
        return waveform.repeat(1, 2, 1)
    if channels == 2:
        return waveform
    raise ValueError(
        "h3_masked_extension: %s has %d channels. Downmix multichannel audio "
        "to stereo before this node; silently taking two channels can destroy "
        "the source mix." % (label, channels)
    )


def _resample_waveform(waveform, source_sr, target_sr, label):
    source_sr = int(source_sr)
    target_sr = int(target_sr)
    if source_sr == target_sr:
        return waveform
    if torchaudio is None:
        raise RuntimeError(
            "h3_masked_extension: %s is %d Hz but %d Hz is required and "
            "torchaudio is unavailable" % (label, source_sr, target_sr)
        )
    return torchaudio.functional.resample(waveform, source_sr, target_sr)


def _conform_waveform_length(waveform, want, label, max_fractional_change=0.005):
    """Conform a small decoder/container duration mismatch to the exact AV timeline.

    H3 video frames live on a 24 fps grid while H3 audio latents live on a 40 Hz
    grid.  A valid H3 video run is therefore not always an exact joint AV run.
    For example, 362 video frames map to 603.333 audio ticks, so the generated
    audio latent must use an integer number of ticks and the decoded waveform can
    be a few milliseconds shorter than the exact video duration.

    For these *small* mismatches, appending silence creates an artificial gap at
    every extension seam.  Instead, resample the waveform by the tiny rational
    ratio needed to make its duration match the exact frame-derived sample span.
    Larger mismatches are not treated as timing-grid drift and are rejected
    rather than silently repaired.
    """
    want = int(want)
    have = int(waveform.shape[-1])
    if have == want:
        return waveform
    if want <= 0 or have <= 0:
        raise ValueError(
            "h3_masked_extension: %s has invalid sample length %d -> %d"
            % (label, have, want)
        )

    fractional_change = abs(want - have) / float(want)
    if fractional_change > float(max_fractional_change):
        raise ValueError(
            "h3_masked_extension: %s differs from the exact timeline by %.3f%% "
            "(%d -> %d samples), too large for AV timebase conformance"
            % (label, fractional_change * 100.0, have, want)
        )

    ratio = Fraction(want, have).limit_denominator(10000)
    if torchaudio is not None:
        conformed = torchaudio.functional.resample(
            waveform, int(ratio.denominator), int(ratio.numerator)
        )
    else:
        # Comfy's audio stack normally provides torchaudio.  Keep a dependency-
        # free exact-length fallback for lightweight/mock environments.
        conformed = torch.nn.functional.interpolate(
            waveform,
            size=want,
            mode="linear",
            align_corners=False,
        )

    # Rational approximation / backend rounding can theoretically miss by a
    # sample.  Correct that residual without ever inserting a silence tail.
    got = int(conformed.shape[-1])
    if got != want:
        conformed = torch.nn.functional.interpolate(
            conformed,
            size=want,
            mode="linear",
            align_corners=False,
        )

    _LOG.info(
        "h3_masked_extension: time-conformed %s %d -> %d samples (%.4f%%) "
        "to match exact video timeline",
        label,
        have,
        want,
        (want - have) / float(have) * 100.0,
    )
    return conformed


def _silent_audio(target_sr, frame_count):
    target_sr = int(target_sr)
    want = sample_boundary_from_frames(int(frame_count), target_sr, int(FPS))
    return {
        "waveform": torch.zeros((1, 2, want), dtype=torch.float32, device="cpu"),
        "sample_rate": target_sr,
    }


def _canonical_audio(audio, target_sr, frame_count):
    if audio is None:
        _LOG.info(
            "h3_masked_extension: source has no audio input; using exact-duration silence"
        )
        return _silent_audio(target_sr, frame_count)
    waveform = _stereo_first_batch(audio["waveform"], "source_audio")
    waveform = _resample_waveform(
        waveform, int(audio["sample_rate"]), int(target_sr), "source_audio"
    )
    want = sample_boundary_from_frames(int(frame_count), int(target_sr), int(FPS))
    waveform = _conform_waveform_length(waveform, want, "source audio")
    return {"waveform": waveform, "sample_rate": int(target_sr)}


def _snap_context_length(requested, available, target_frames, *, allow_short_context=False):
    if allow_short_context and requested in (5, 22):
        if requested > min(available, target_frames):
            raise ValueError(f"The requested {requested}-frame context exceeds the available clip length.")
        # Exact video runs. prepare() rounds their audio prefix to 8 or 37
        # ticks; the combine node still places decoded PCM on the video clock.
        return requested
    # A joint H3 AV prefix must satisfy TWO timing constraints:
    #
    #   1) it must be an exact video-VAE run: 5, 22, 39, 56, 73, 90, ...
    #   2) its endpoint must also land exactly on H3's 40-Hz audio grid.
    #
    # At 24 fps / 40 Hz the shared boundaries are:
    #
    #       39, 90, 141, 192, ... frames
    #
    # Allowing video-only runs such as 73 frames creates a fractional audio
    # endpoint (73/24*40 = 121.666... ticks). That cannot be represented as
    # one exact protected AV seam and can cause either an encoder-length
    # mismatch or an audio/video phase shift.
    #
    # Context length is allowed to cover the full target (a fully preserved
    # latent with no generate rows); prepare() logs a warning for that case
    # since sampling it directly is a no-op unless the noise_mask is replaced
    # downstream (e.g. by a graduated fade mask).
    cap = min(int(requested), int(available), int(target_frames))
    run = largest_h3_video_run(cap)
    while run >= 5 and not is_exact_av_boundary(run):
        run = largest_h3_video_run(run - 1)

    if run < 39:
        raise ValueError(
            "h3_masked_extension: need at least 39 usable source frames for an "
            "exact H3 video+audio context boundary at 24 fps / 40 Hz"
        )

    if run != int(requested):
        _LOG.warning(
            "h3_masked_extension: context_length %d -> exact H3 AV prefix %d "
            "(shared AV runs are 39, 90, 141, 192, ...)",
            int(requested), run,
        )
    return run


def _apply_audio_context_feather(audio_mask, audio_steps, feather_ticks, start=0):
    """Protect an audio prefix with an optional half-cosine 0->1 release.

    H3 mask semantics are 0=preserve and 1=generate. The total protected
    context duration is unchanged; only the final ``feather_ticks`` latent
    positions transition fractionally toward generation. ``start`` offsets the
    protected window for interior inserts (default 0 = prefix at the origin).
    """
    audio_steps = int(audio_steps)
    start = int(start)
    feather = max(0, min(int(feather_ticks), audio_steps))
    hard = audio_steps - feather
    if hard > 0:
        audio_mask[..., start:start + hard] = 0.0
    if feather > 0:
        i = torch.arange(
            1, feather + 1, device=audio_mask.device, dtype=audio_mask.dtype
        )
        ramp = 0.5 - 0.5 * torch.cos(torch.pi * i / float(feather))
        shape = [1] * audio_mask.ndim
        shape[-1] = feather
        audio_mask[..., start + hard:start + audio_steps] = ramp.view(*shape)
    return audio_mask


def _decode_h3_video_cpu(vae, latent):
    images = vae.decode(latent)
    if getattr(images, "ndim", 0) == 5 and int(images.shape[0]) == 1:
        images = images[0]
    if getattr(images, "ndim", 0) != 4:
        raise ValueError(
            "h3_video_decode: video VAE decode returned %s; expected 4-D frames"
            % (tuple(getattr(images, "shape", ())),)
        )
    if int(images.shape[-1]) in (3, 4):
        images = images[..., :3]
    elif int(images.shape[1]) in (3, 4):
        images = images.movedim(1, -1)[..., :3]
    else:
        raise ValueError(
            "h3_video_decode: cannot infer RGB channel axis from %s"
            % (tuple(images.shape),)
        )
    return images.detach().to(device="cpu", dtype=torch.float32).contiguous()


def _decode_h3_audio_cpu(audio_vae, latent):
    waveform = audio_vae.decode(latent).movedim(-1, 1)
    std = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    waveform = waveform / std
    sr = int(
        getattr(
            audio_vae, "audio_sample_rate_output",
            getattr(audio_vae, "audio_sample_rate", 44100),
        )
    )
    return waveform.detach().to(device="cpu", dtype=torch.float32), sr


def _release_decode_memory():
    gc.collect()
    try:
        import comfy.model_management as model_management
        model_management.soft_empty_cache()
    except Exception:
        pass


class SmartH3GeneratedAVMaskedContext:
    """Continue from a previous generated H3 clip directly in latent space.

    Unlike ExistingVideoMaskedContext, this node does not decode and re-encode
    the previous clip. It copies the previous clip's final valid H3 video/audio
    latent run into the new target's prefix and protects both streams with
    per-token mask=0. This is the preferred way to chain generated H3 clips.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {
                    "tooltip": "Fresh target AV latent from MiniMax H3 Image/Reference to Video."
                }),
                "source_latent": ("LATENT", {
                    "tooltip": "Previous generated H3 AV latent. Its final AV run is copied directly into the new target prefix."
                }),
                "context_length": ("INT", {
                    "default": 39, "min": 5, "max": 9999,
                    "tooltip": "Protected AV prefix. Snaps to shared 24-fps video / 40-Hz audio boundaries: 39/90/141/192/... frames."
                }),
                "audio_feather_ticks": ("INT", {
                    "default": 8, "min": 0, "max": 256,
                    "tooltip": "Half-cosine release across the final audio-latent context ticks. 0 = hard audio mask; 8 = 0.2 s at H3's 40 Hz audio latent rate."
                }),
            }
        }

    RETURN_TYPES = ("LATENT", "INT")
    RETURN_NAMES = ("latent", "trim_frames")
    FUNCTION = "prepare"
    CATEGORY = "slikvik/H3"
    DESCRIPTION = (
        "Chain generated H3 clips without a decode/re-encode round trip. The "
        "previous clip's final joint video/audio latent run is copied into the "
        "new target prefix and protected with AV noise-mask 0; only the future "
        "region denoises."
    )

    def prepare(self, latent, source_latent, context_length=39, audio_feather_ticks=8, *,
                allow_short_context=False, drop_last=0):
        _require_h3_mask_support()
        target_video, target_audio = _streams_from_latent(latent)
        source_video, source_audio = _streams_from_latent(source_latent)

        if int(target_video.shape[0]) != 1 or int(target_audio.shape[0]) != 1:
            raise ValueError(
                "h3_masked_extension: generated-latent continuation currently supports target batch size 1"
            )
        if int(source_video.shape[0]) != 1 or int(source_audio.shape[0]) != 1:
            raise ValueError(
                "h3_masked_extension: generated-latent continuation currently supports source batch size 1"
            )

        target_frames = _pixel_frames(int(target_video.shape[2]))
        source_frames = _pixel_frames(int(source_video.shape[2]))
        n = _snap_context_length(context_length, source_frames, target_frames, allow_short_context=allow_short_context)

        # H3-valid pixel runs 5/22/39/... map to temporal latent runs
        # 2/7/12/... . Both full H3 clips and valid context runs are 2 mod 5
        # latent steps, so the source tail starts at the same temporal phase as
        # the target prefix. Direct slicing is therefore phase-aligned.
        video_steps = 2 + 5 * ((n - 5) // 17)
        if drop_last < 0 or drop_last % 17 or drop_last > n - 5:
            raise ValueError(f"drop_last must be a multiple of 17 and leave at least 5 of the {n} overlap frames held.")
        held_steps = video_steps - 5 * (drop_last // 17)
        if _pixel_frames(video_steps) != n:
            raise RuntimeError(
                "h3_masked_extension: internal H3 context mapping failed for %d frames" % n
            )
        audio_steps = int(round(n / FPS * AUDIO_HZ))

        if video_steps >= int(target_video.shape[2]):
            raise ValueError(
                "h3_masked_extension: video context consumes the whole target latent"
            )
        if audio_steps >= int(target_audio.shape[-1]):
            raise ValueError(
                "h3_masked_extension: audio context consumes the whole target latent"
            )
        if int(source_video.shape[2]) < video_steps:
            raise ValueError(
                "h3_masked_extension: source latent has too few video steps for the requested context"
            )
        if int(source_audio.shape[-1]) < audio_steps:
            raise ValueError(
                "h3_masked_extension: source latent has too few audio steps for the requested context"
            )

        if tuple(source_video.shape[1:2] + source_video.shape[3:]) != tuple(
            target_video.shape[1:2] + target_video.shape[3:]
        ):
            raise ValueError(
                "h3_masked_extension: source/target video latent geometry differs: %s vs %s. "
                "Keep chained clips at the same H3 resolution."
                % (tuple(source_video.shape), tuple(target_video.shape))
            )
        if tuple(source_audio.shape[1:3]) != tuple(target_audio.shape[1:3]):
            raise ValueError(
                "h3_masked_extension: source/target audio latent geometry differs: %s vs %s"
                % (tuple(source_audio.shape), tuple(target_audio.shape))
            )

        out_video = target_video.clone()
        out_audio = target_audio.clone()
        out_video[:, :, :held_steps] = source_video[:, :, -video_steps:][:, :, :held_steps].to(
            device=out_video.device, dtype=out_video.dtype
        )
        out_audio[..., :audio_steps] = source_audio[..., -audio_steps:].to(
            device=out_audio.device, dtype=out_audio.dtype
        )

        video_mask = torch.ones(
            (1, 1, int(out_video.shape[2]), int(out_video.shape[3]), int(out_video.shape[4])),
            device=out_video.device, dtype=torch.float32,
        )
        audio_mask = torch.ones(
            (1, 1, int(out_audio.shape[2]), int(out_audio.shape[3])),
            device=out_audio.device, dtype=torch.float32,
        )
        video_mask[:, :, :held_steps] = 0.0
        _apply_audio_context_feather(audio_mask, audio_steps, audio_feather_ticks)

        out = latent.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((out_video, out_audio))
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))

        _LOG.info(
            "h3_masked_extension: %d-frame AV overlap, %d video frames held (%d latent steps), %d audio steps before feather; target %d frames",
            n, n - drop_last, held_steps, audio_steps, target_frames,
        )
        return (out, n)


def _require_h3_mask_support():
    """MODIFIED: the original pack patched in PR #15375 support on older ComfyUI builds.
    This port requires native support and checks for it instead."""
    import inspect
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
        params = inspect.signature(MiniMaxH3Model.forward).parameters
        if "denoise_mask" in params and "audio_denoise_mask" in params:
            return True
    except Exception:
        pass
    raise RuntimeError(
        "H3 Generated AV Masked Context needs ComfyUI with native MiniMax H3 per-token video/audio "
        "noise masks (ComfyUI PR #15375). Update ComfyUI.")
