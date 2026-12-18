# Ported into SmartTools from ComfyUI-H3-LatentAnchor; supporting code is local.
# This file contains code ported from ComfyUI-H3-Motion-Context-MultiRef
# (https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef), itself a modified
# version of ComfyUI-H3-Motion-Context by NikoDemon80.
# Copyright (C) 2026 NikoDemon80 and contributors. Licensed under the GNU General Public
# License v3.0 (see LICENSE-GPL-3.0 in this folder).
#
# MODIFIED: extracted into a self-contained module (H3 Stream AV Extensions to VHS). Only the code these nodes
# need was kept; imports between the original pack's files were replaced with imports
# from this pack's own modules. The start mode is now a dropdown on the stream node itself
# ("start with T2V/I2V" / "start from existing video") instead of an input fed by a
# separate start-mode node; older string values are still accepted. An optional colour
# correction (h3_stream_colour.py) measures each hop's colour drift at the joins and removes it
# before frames reach Video Combine.

from __future__ import annotations
import tempfile
import os
import folder_paths
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
import logging
import torch
from .h3_mc_core import (
    _cfr_index_map, _decode_h3_audio_cpu, _decode_h3_video_cpu, _conform_waveform_length,
    _pixel_frames, _release_decode_memory, _resample_waveform, _resize_images, _stereo_first_batch,
    _canonical_audio, _streams_from_latent, _snap_context_length as _snap_av_context_length,
)
from .h3_mc_timing import sample_boundary_from_frames
from .h3_stream_colour import SeamColourCorrector, join_positions

FPS = 24.0


_LOG = logging.getLogger("h3_motion_context.streaming_vhs")


def _rgb_gib(frames, height, width):
    return int(frames) * int(height) * int(width) * 3 * 4 / float(1024 ** 3)


class _OneShotFrameSequence:
    """Let the encoder probe dimensions and consume a single decode pass."""

    def __init__(self, frame_count, generator_factory):
        self._frame_count = int(frame_count)
        self._generator_factory = generator_factory
        self._generator = None
        self._first = None
        self._primed = False
        self._iterated = False

    def __len__(self):
        return self._frame_count

    def _prime(self):
        if self._primed:
            return
        self._generator = iter(self._generator_factory())
        try:
            self._first = next(self._generator).detach().clone()
        except StopIteration as exc:
            raise RuntimeError("h3_streaming_vhs: frame stream produced no frames") from exc
        self._primed = True

    def __getitem__(self, index):
        if int(index) != 0:
            raise IndexError(
                "h3_streaming_vhs: internal frame stream only supports the first-frame probe"
            )
        self._prime()
        return self._first

    def __iter__(self):
        if self._iterated:
            raise RuntimeError("h3_streaming_vhs: frame stream is one-shot")
        self._prime()
        self._iterated = True
        first = self._first
        self._first = None
        yield first
        yield from self._generator


def _yield_segments_and_hold(segments, hold_frames):
    """Yield all but the final ``hold_frames`` and return a detached CPU tail.

    The returned tail is the only RGB history kept for the next seam.  It is
    cloned so it does not keep the much larger decoded clip storage alive.
    """
    segments = [seg for seg in segments if seg is not None and int(seg.shape[0]) > 0]
    total = sum(int(seg.shape[0]) for seg in segments)
    hold = max(0, min(int(hold_frames), total))
    emit = total - hold
    remainders = []

    for seg in segments:
        n = int(seg.shape[0])
        take = min(n, emit)
        if take > 0:
            for frame in seg[:take]:
                yield frame
            emit -= take
        if take < n:
            remainders.append(seg[take:])

    if emit != 0:
        raise RuntimeError("h3_streaming_vhs: internal frame accounting error")
    if hold == 0:
        return None

    if not remainders:
        raise RuntimeError("h3_streaming_vhs: failed to retain requested seam tail")
    if len(remainders) == 1:
        tail = remainders[0].detach().to(device="cpu", dtype=torch.float32).clone()
    else:
        tail = torch.cat(remainders, dim=0).detach().to(device="cpu", dtype=torch.float32)
    if int(tail.shape[0]) != hold:
        raise RuntimeError(
            f"h3_streaming_vhs: retained {int(tail.shape[0])} frames, expected {hold}"
        )
    return tail.contiguous()


def _seam_overlaps(raw_frames, contexts, overlap, releases=None):
    """Return overlap frames for each seam using the existing assembler rules."""
    overlaps = [0] * len(raw_frames)
    write_frame = int(raw_frames[0])
    overlap = max(0, int(overlap))
    for i in range(1, len(raw_frames)):
        released = releases[i] if releases is not None else 0
        ov = min(overlap, int(contexts[i]) - released, write_frame - released)
        overlaps[i] = ov
        write_frame += int(raw_frames[i]) - int(contexts[i])
    return overlaps


def _generated_frame_generator(video_vae, videos, raw_frames, contexts, overlap, log_prefix, releases=None):
    """Stream generated H3 clips with the same seam math as the old full buffer."""
    releases = releases if releases is not None else [0] * len(raw_frames)
    seam_ovs = _seam_overlaps(raw_frames, contexts, overlap, releases)
    tail = None

    for i, video_latent in enumerate(videos):
        decoded = _decode_h3_video_cpu(video_vae, video_latent)
        if int(decoded.shape[0]) != int(raw_frames[i]):
            raise RuntimeError(
                f"{log_prefix}: Clip {i + 1} video decode produced "
                f"{int(decoded.shape[0])} frames; expected {int(raw_frames[i])}"
            )

        if i == 0:
            segments = [decoded]
        else:
            released = releases[i]
            ctx = int(contexts[i]) - released
            ov = int(seam_ovs[i])
            if released:
                tail = tail[:-released]
            if ov > 0:
                if tail is None or int(tail.shape[0]) != ov:
                    raise RuntimeError(
                        f"{log_prefix}: seam {i} retained tail mismatch "
                        f"({0 if tail is None else int(tail.shape[0])} != {ov})"
                    )
                dst = decoded[ctx - ov : ctx]
                alpha = torch.linspace(
                    0.0, 1.0, ov + 2, dtype=torch.float32, device="cpu"
                )[1:-1].view(-1, 1, 1, 1)
                tail.mul_(1.0 - alpha).add_(dst * alpha)
                del dst, alpha
                segments = [tail, decoded[ctx:]]
            else:
                segments = [decoded[ctx:]]
                tail = None

        next_hold = seam_ovs[i + 1] + releases[i + 1] if i + 1 < len(raw_frames) else 0
        new_tail = yield from _yield_segments_and_hold(segments, next_hold)
        tail = new_tail
        del decoded, segments, new_tail
        _release_decode_memory()

    if tail is not None:
        raise RuntimeError(f"{log_prefix}: unflushed seam tail after final clip")


def _existing_base_and_generated_extensions_generator(
    video_vae,
    source_frames,
    source_idx,
    width,
    height,
    crop,
    extension_videos,
    raw_frames,
    contexts,
    overlap,
):
    """Stream an existing source followed by generated extension clips."""
    # Build the same seam-overlap plan as [base, ext1, ext2, ...].
    all_frames = [int(source_idx.numel())] + [int(x) for x in raw_frames]
    all_contexts = [0] + [int(x) for x in contexts]
    seam_ovs = _seam_overlaps(all_frames, all_contexts, overlap)
    first_hold = int(seam_ovs[1]) if len(all_frames) > 1 else 0

    # Stream the CFR-resampled/resized source in small chunks.  Only its final
    # seam tail is copied out of the source batch.
    base_frames = int(source_idx.numel())
    emit_upto = base_frames - first_hold
    tail_parts = []
    chunk = 32
    for start in range(0, base_frames, chunk):
        end = min(base_frames, start + chunk)
        ids = source_idx[start:end]
        part = source_frames.index_select(0, ids)
        part = _resize_images(part, width, height, crop).detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        local_emit = max(0, min(int(part.shape[0]), emit_upto - start))
        if local_emit > 0:
            for frame in part[:local_emit]:
                yield frame
        if local_emit < int(part.shape[0]):
            tail_parts.append(part[local_emit:].clone())
        del part

    if first_hold > 0:
        tail = tail_parts[0] if len(tail_parts) == 1 else torch.cat(tail_parts, dim=0)
        tail = tail.contiguous()
        if int(tail.shape[0]) != first_hold:
            raise RuntimeError(
                f"h3_streaming_av: retained {int(tail.shape[0])} source frames, expected {first_hold}"
            )
    else:
        tail = None
    del tail_parts
    _release_decode_memory()

    for ext_i, video_latent in enumerate(extension_videos, start=1):
        decoded = _decode_h3_video_cpu(video_vae, video_latent)
        expected = int(raw_frames[ext_i - 1])
        if int(decoded.shape[0]) != expected:
            raise RuntimeError(
                f"h3_streaming_av: Extension {ext_i} video decode produced "
                f"{int(decoded.shape[0])} frames; expected {expected}"
            )
        ctx = int(contexts[ext_i - 1])
        ov = int(seam_ovs[ext_i])
        if ov > 0:
            if tail is None or int(tail.shape[0]) != ov:
                raise RuntimeError(
                    f"h3_streaming_av: Extension {ext_i} retained tail mismatch"
                )
            dst = decoded[ctx - ov : ctx]
            alpha = torch.linspace(0.0, 1.0, ov + 2, dtype=torch.float32)[1:-1].view(
                -1, 1, 1, 1
            )
            tail.mul_(1.0 - alpha).add_(dst * alpha)
            del dst, alpha
            segments = [tail, decoded[ctx:]]
        else:
            tail = None
            segments = [decoded[ctx:]]

        next_hold = int(seam_ovs[ext_i + 1]) if ext_i + 1 < len(all_frames) else 0
        new_tail = yield from _yield_segments_and_hold(segments, next_hold)
        tail = new_tail
        del decoded, segments, new_tail
        _release_decode_memory()

    if tail is not None:
        raise RuntimeError("h3_streaming_av: unflushed seam tail after final extension")


def _assemble_av_audio(
    audio_vae,
    mode,
    base_frames,
    base_audio_latent,
    source_audio,
    ext_streams,
    raw_frames,
    contexts,
):
    """Assemble AV audio with the continuation owning each protected overlap.

    Every extension already contains the previous clip's protected audio context.
    Keep that full decoded extension audio on the final timeline and replace the
    corresponding tail of the preceding clip.  This preserves the generation-side
    audio feather inside the protected prefix instead of discarding it at assembly.
    """
    audio_sr = int(
        getattr(
            audio_vae,
            "audio_sample_rate_output",
            getattr(audio_vae, "audio_sample_rate", 44100),
        )
    )
    final_frames = int(base_frames) + sum(
        int(raw_frames[i]) - int(contexts[i]) for i in range(len(raw_frames))
    )
    total_samples = sample_boundary_from_frames(final_frames, audio_sr, FPS)
    audio_out = torch.empty((1, 2, total_samples), dtype=torch.float32, device="cpu")

    if mode == "existing_video":
        canonical = _canonical_audio(source_audio, audio_sr, int(base_frames))
        wave = canonical["waveform"].detach().to("cpu", torch.float32)
        want = sample_boundary_from_frames(int(base_frames), audio_sr, FPS)
    else:
        wave, got_sr = _decode_h3_audio_cpu(audio_vae, base_audio_latent)
        wave = _stereo_first_batch(wave, "starter audio")
        wave = _resample_waveform(wave, got_sr, audio_sr, "starter audio")
        want = sample_boundary_from_frames(int(base_frames), audio_sr, FPS)
        wave = _conform_waveform_length(wave, want, "starter audio")

    # Seed the buffer with the complete base clip. Each extension below overwrites
    # the previous clip's final protected-context span with its own full prefix.
    audio_out[..., :want].copy_(wave[..., :want])
    del wave
    _release_decode_memory()

    cumulative_frames = int(base_frames)
    for i, (_video_latent, audio_latent) in enumerate(ext_streams):
        wave, got_sr = _decode_h3_audio_cpu(audio_vae, audio_latent)
        wave = _stereo_first_batch(wave, f"Extension {i + 1} audio")
        wave = _resample_waveform(wave, got_sr, audio_sr, f"Extension {i + 1} audio")

        extension_start_frame = cumulative_frames - int(contexts[i])
        extension_end_frame = extension_start_frame + int(raw_frames[i])
        extension_start_sample = sample_boundary_from_frames(
            extension_start_frame, audio_sr, FPS
        )
        extension_end_sample = sample_boundary_from_frames(
            extension_end_frame, audio_sr, FPS
        )
        expected_full = extension_end_sample - extension_start_sample
        wave = _conform_waveform_length(
            wave, expected_full, f"Extension {i + 1} full audio"
        ).detach().to("cpu", torch.float32)

        if extension_start_sample < 0 or extension_end_sample > total_samples:
            raise RuntimeError(
                f"h3_streaming_av: Extension {i + 1} audio maps outside final timeline"
            )

        audio_out[..., extension_start_sample:extension_end_sample].copy_(
            wave[..., :expected_full]
        )
        _LOG.info(
            "h3_streaming_av: Extension %d owns %d-frame protected audio overlap "
            "from absolute frame %d",
            i + 1,
            int(contexts[i]),
            extension_start_frame,
        )
        cumulative_frames = extension_end_frame
        del wave
        _release_decode_memory()

    if cumulative_frames != final_frames:
        raise RuntimeError(
            f"h3_streaming_av: audio timeline ended at frame {cumulative_frames}, "
            f"expected {final_frames}"
        )
    return {"waveform": audio_out, "sample_rate": audio_sr}


def _encoding_inputs(filename_default, trim_default):
    return {
        "filename_prefix": ("STRING", {"default": filename_default}),
        "pix_fmt": (["yuv420p", "yuv420p10le", "lossless_ffv1"], {"default": "yuv420p"}),
        "crf": ("INT", {"default": 19, "min": 0, "max": 100, "step": 1}),
        "save_metadata": ("BOOLEAN", {"default": False}),
        "trim_to_audio": ("BOOLEAN", {"default": bool(trim_default)}),
        "save_output": ("BOOLEAN", {"default": True}),
    }


def _expand_output_prefix(prefix, now=None):
    """Resolve Comfy-style date folders for UI and API callers (server local time)."""
    now = now or datetime.now()
    values = {"yyyy": f"{now.year:04d}", "yy": f"{now.year % 100:02d}",
              "MM": f"{now.month:02d}", "dd": f"{now.day:02d}",
              "HH": f"{now.hour:02d}", "hh": f"{now.hour % 12 or 12:02d}",
              "mm": f"{now.minute:02d}", "ss": f"{now.second:02d}"}
    def expand(match):
        pattern = match.group(1)
        # Only documented date tokens and safe separators are supported.
        parts = re.findall(r"yyyy|yy|MM|dd|HH|hh|mm|ss|[^A-Za-z]", pattern)
        if "".join(parts) != pattern:
            raise ValueError("Unsupported date token; use yyyy, yy, MM, dd, HH, hh, mm, ss.")
        return "".join(values.get(part, part) for part in parts)
    value = re.sub(r"%date:([^%]+)%", expand, str(prefix)).replace("\\", "/")
    if (not value or PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts
            or re.search(r"[<>:\x00-\x1f]", value) or "%date:" in value):
        raise ValueError("Output prefix must be a relative filename/subfolder inside ComfyUI output.")
    return value


def _encode_stream(
    frames,
    audio,
    filename_prefix,
    pix_fmt,
    crf,
    save_metadata,
    trim_to_audio,
    save_output,
    prompt,
    extra_pnginfo,
    unique_id,
):
    from ..SmartSaveVideo import encode_video

    prefix = _expand_output_prefix(filename_prefix)
    root = Path(folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory())
    destination = (root / prefix).parent.resolve()
    if not destination.is_relative_to(root.resolve()):
        raise ValueError("Output prefix must be inside the ComfyUI output folder.")
    destination.mkdir(parents=True, exist_ok=True)
    stem = Path(prefix).name
    lossless = pix_fmt == "lossless_ffv1"
    preset = "ffv1-mkv" if lossless else "h264-mp4"
    # Encode privately so failed jobs leave no partial video and parallel jobs
    # can safely publish to the same prefix.
    with tempfile.TemporaryDirectory(dir=destination) as staging:
        encoded, _ = encode_video(
            images=frames, frame_rate=24, loop_count=0, filename_prefix="video",
            format_name=preset, pingpong=False, output_dir=staging, audio=audio,
            inc_audio=True, prompt=prompt, extra_pnginfo=extra_pnginfo,
            pix_fmt="rgb48le" if lossless else pix_fmt, crf=int(crf),
            input_color_depth="16bit" if lossless or pix_fmt == "yuv420p10le" else "8bit",
            save_metadata=save_metadata, trim_to_audio=trim_to_audio,
        )
        counter = 1
        while True:
            path = destination / f"{stem}_{counter:05d}{Path(encoded).suffix}"
            try:
                path.touch(exist_ok=False)
                break
            except FileExistsError:
                counter += 1
        try:
            os.replace(encoded, path)
        except OSError:
            path.unlink()
            raise

    preview = {"filename": path.name, "subfolder": os.path.dirname(prefix),
               "type": "output" if save_output else "temp"}
    return {"ui": {"images": [preview], "animated": (True,),
                   "gifs": [dict(preview, format="video/" + preset, frame_rate=24)]},
            "result": ((bool(save_output), [str(path)]),)}


START_T2V_I2V = "start with T2V/I2V"
START_EXISTING_VIDEO = "start from existing video"
START_MODES = [START_T2V_I2V, START_EXISTING_VIDEO]


def _normalize_start_mode(value):
    """Dropdown choice (or an older string value) -> internal mode: 'existing_video' or 'generated'.
    Accepts the start-mode node's old outputs too ('load_video', 'generate_starter')."""
    v = str(value or "").strip().lower()
    if v in ("start from existing video", "existing video", "existing_video", "load_video"):
        return "existing_video"
    return "generated"


class SmartH3StreamAVExtensionsToVHS:
    """Stream a modular AV Extension timeline directly into FFmpeg video output.

    The frontend exposes a user-selected number of ``extension_N`` sockets.
    Backend support is deliberately wider than the shipped six-extension
    example so the node can be reused in custom workflows.  Disconnected
    extension sockets are ignored instead of being treated as errors.
    """

    MAX_EXTENSIONS = 64
    DEFAULT_EXTENSION_INPUTS = 6

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "video_vae": ("VAE",),
            "audio_vae": ("VAE",),
            "input_count": (
                "INT",
                {
                    "default": cls.DEFAULT_EXTENSION_INPUTS,
                    "min": 1,
                    "max": cls.MAX_EXTENSIONS,
                    "step": 1,
                    "tooltip": (
                        "Number of extension latent sockets shown by the node. "
                        "Set this value, then click Update inputs."
                    ),
                },
            ),
            "context_frames": ("INT", {"default": 39, "min": 5, "max": 9999}),
            "video_overlap_frames": (
                "INT",
                {"default": 39, "min": 0, "max": 9999},
            ),
            "source_fps": (
                "FLOAT",
                {"default": 24.0, "min": 24.0, "max": 24.0, "step": 0.001},
            ),
            "crop": (["disabled", "center"], {"default": "disabled"}),
        }
        required.update(_encoding_inputs("video/masked_av_extension", True))
        optional = {
            "source_frames": ("IMAGE", {"lazy": True}),
            "source_audio": ("AUDIO", {"lazy": True}),
            "starter_latent": ("LATENT", {"lazy": True}),
            # Optional execution-order gate. In the bundled AV Extension workflow
            # this is fed by the last enabled per-extension VHS preview. Requesting
            # it before any final-stream latent makes that preview finish first.
            # Custom workflows may leave it disconnected.
            "preview_gate": ("VHS_FILENAMES", {"lazy": True}),
            # Optional compatibility/controller cap.  The bundled AV Extension
            # workflow connects this to its controller parameter so bypassed
            # sampler groups above the active count remain lazy.  Custom users
            # can leave it disconnected and simply connect any of the visible
            # extension sockets they need.
            "active_extensions": (
                "INT",
                {
                    "forceInput": True,
                    "tooltip": (
                        "Optional cap on extension sockets considered. Leave "
                        "unconnected for modular/custom workflows."
                    ),
                },
            ),
        }
        # The browser extension hides sockets above input_count. Declaring the
        # full supported range here keeps prompt validation/backend execution
        # compatible with dynamically added sockets.
        for i in range(1, cls.MAX_EXTENSIONS + 1):
            optional[f"extension_{i}"] = ("LATENT", {"lazy": True})
        # Added last so saved workflows keep their existing widget values in place.
        optional["start_mode"] = (START_MODES, {
            "default": START_T2V_I2V,
            "tooltip": ("start with T2V/I2V: the first clip is a generated latent (starter_latent). "
                        "start from existing video: the chain extends source_frames + source_audio."),
        })
        # Colour correction, appended at the end so saved widget values stay in place.
        optional["colour_anchor"] = ("BOOLEAN", {
            "default": False,
            "tooltip": "Remove the colour drift H3 adds at each hop (a little desaturation, dimmer lights and "
                       "a slight tint per clip). Each join's step is measured from the frames just before and "
                       "after it, where the scene is continuous, and undone clip by clip. Joins with a cut or "
                       "very fast motion are skipped. Applied only to the written frames; never feeds back "
                       "into the chain."})
        optional["colour_strength"] = ("FLOAT", {
            "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
            "tooltip": "How much of the measured drift to remove (1 = all of it)."})
        return {
            "required": required,
            "optional": optional,
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("VHS_FILENAMES",)
    RETURN_NAMES = ("Filenames",)
    FUNCTION = "stream_to_vhs"
    # SmartTools exposes this as a standalone output: no separate sink node is needed.
    OUTPUT_NODE = True
    HAS_INTERMEDIATE_OUTPUT = True
    CATEGORY = "slikvik/H3"
    DESCRIPTION = (
        "Modular low-RAM AV Extension final output. Set Input Count and click "
        "Update inputs to expose as many extension latent sockets as needed. "
        "Disconnected sockets are skipped. Clips are decoded one at a time and "
        "streamed directly into FFmpeg without materializing the full RGB movie."
    )

    @classmethod
    def _extension_limit(cls, input_count, active_extensions=None):
        configured = max(1, min(cls.MAX_EXTENSIONS, int(input_count)))
        if active_extensions is None:
            return configured
        return min(configured, max(0, int(active_extensions)))

    def check_lazy_status(
        self,
        video_vae,
        audio_vae,
        input_count,
        context_frames,
        video_overlap_frames,
        source_fps,
        crop,
        filename_prefix,
        pix_fmt,
        crf,
        save_metadata,
        trim_to_audio,
        save_output,
        source_frames=None,
        source_audio=None,
        starter_latent=None,
        active_extensions=None,
        **kwargs,
    ):
        # Strict ordering: if a VHS preview gate is connected, resolve it before
        # asking ComfyUI for any of the expensive final-stream inputs. This keeps
        # the last enabled extension preview visible before final assembly starts.
        if "preview_gate" in kwargs and kwargs["preview_gate"] is None:
            return ["preview_gate"]

        needed = []
        if _normalize_start_mode(kwargs.get("start_mode", START_T2V_I2V)) == "existing_video":
            if source_frames is None:
                needed.append("source_frames")
            if source_audio is None:
                needed.append("source_audio")
        elif starter_latent is None:
            needed.append("starter_latent")

        # Optional inputs that are not connected are absent from kwargs.
        # Connected lazy inputs are present with value None until evaluated.
        # Request only those connected sockets; gaps are intentionally valid.
        limit = self._extension_limit(input_count, active_extensions)
        for i in range(1, limit + 1):
            name = f"extension_{i}"
            if name in kwargs and kwargs[name] is None:
                needed.append(name)
        return needed

    def stream_to_vhs(
        self,
        video_vae,
        audio_vae,
        start_mode=START_T2V_I2V,
        input_count=DEFAULT_EXTENSION_INPUTS,
        context_frames=39,
        video_overlap_frames=39,
        source_fps=24.0,
        crop="disabled",
        filename_prefix="video/masked_av_extension",
        pix_fmt="yuv420p",
        crf=19,
        save_metadata=False,
        trim_to_audio=True,
        save_output=True,
        source_frames=None,
        source_audio=None,
        starter_latent=None,
        preview_gate=None,
        active_extensions=None,
        prompt=None,
        extra_pnginfo=None,
        unique_id=None,
        **kwargs,
    ):
        limit = self._extension_limit(input_count, active_extensions)
        extension_latents = []
        extension_slots = []
        for i in range(1, limit + 1):
            name = f"extension_{i}"
            value = kwargs.get(name)
            if value is None:
                continue
            extension_slots.append(i)
            extension_latents.append(value)

        if not extension_latents:
            cap_text = (
                f" (active_extensions cap={int(active_extensions)})"
                if active_extensions is not None else ""
            )
            raise ValueError(
                "h3_streaming_av: connect at least one extension latent within "
                f"the first {limit} configured input socket(s){cap_text}"
            )

        count = len(extension_latents)
        ext_streams = [_streams_from_latent(x) for x in extension_latents]
        ext_videos = [video for video, _audio in ext_streams]
        raw_frames = [_pixel_frames(int(video.shape[2])) for video in ext_videos]
        width = int(ext_videos[0].shape[4]) * 16
        height = int(ext_videos[0].shape[3]) * 16
        for video in ext_videos[1:]:
            if int(video.shape[4]) * 16 != width or int(video.shape[3]) * 16 != height:
                raise ValueError(
                    "h3_streaming_av: all H3 extension clips must use one resolution"
                )

        mode = _normalize_start_mode(start_mode)
        if mode == "existing_video":
            if source_frames is None:
                raise ValueError(
                    "h3_streaming_av: Existing Video start requires source frames"
                )
            source_idx = _cfr_index_map(
                int(source_frames.shape[0]), float(source_fps), source_frames.device, FPS
            )
            base_frames = int(source_idx.numel())
            base_video_latent = None
            base_audio_latent = None
        else:
            if starter_latent is None:
                raise ValueError("h3_streaming_av: generated start requires starter_latent")
            base_video_latent, base_audio_latent = _streams_from_latent(starter_latent)
            base_frames = _pixel_frames(int(base_video_latent.shape[2]))
            source_idx = None
            if (
                int(base_video_latent.shape[4]) * 16 != width
                or int(base_video_latent.shape[3]) * 16 != height
            ):
                raise ValueError(
                    "h3_streaming_av: starter and extensions must use one resolution"
                )

        contexts = []
        available = base_frames
        for frames in raw_frames:
            ctx = _snap_av_context_length(int(context_frames), available, frames)
            contexts.append(ctx)
            available = frames

        final_frames = base_frames + sum(
            int(raw_frames[i]) - int(contexts[i]) for i in range(count)
        )
        audio = _assemble_av_audio(
            audio_vae,
            mode,
            base_frames,
            base_audio_latent,
            source_audio,
            ext_streams,
            raw_frames,
            contexts,
        )

        if mode == "existing_video":
            factory = lambda: _existing_base_and_generated_extensions_generator(
                video_vae,
                source_frames,
                source_idx,
                width,
                height,
                crop,
                ext_videos,
                raw_frames,
                contexts,
                video_overlap_frames,
            )
        else:
            videos = [base_video_latent] + ext_videos
            all_raw = [base_frames] + raw_frames
            all_contexts = [0] + contexts
            factory = lambda: _generated_frame_generator(
                video_vae,
                videos,
                all_raw,
                all_contexts,
                video_overlap_frames,
                "h3_streaming_av",
            )

        if kwargs.get("colour_anchor", False):
            clip_frames = [base_frames] + [int(x) for x in raw_frames]
            clip_contexts = [0] + [int(x) for x in contexts]
            corrector = SeamColourCorrector(
                join_positions(clip_frames, clip_contexts),
                overlaps=_seam_overlaps(clip_frames, clip_contexts, video_overlap_frames)[1:],
                strength=kwargs.get("colour_strength", 1.0),
            )
            raw_factory = factory
            factory = lambda: corrector.stream(raw_factory())
        frames = _OneShotFrameSequence(final_frames, factory)
        max_hold = max(
            _seam_overlaps(
                [base_frames] + raw_frames,
                [0] + contexts,
                video_overlap_frames,
            )
        )
        _LOG.info(
            "h3_streaming_av: streaming %d frames from %s + %d connected extensions "
            "(slots %s) into FFmpeg; old final RGB buffer %.2f GiB is not allocated; "
            "max retained seam %d frames (%.2f GiB)",
            final_frames,
            mode,
            count,
            ",".join(str(i) for i in extension_slots),
            _rgb_gib(final_frames, height, width),
            max_hold,
            _rgb_gib(max_hold, height, width),
        )
        return _encode_stream(
            frames,
            audio,
            filename_prefix,
            pix_fmt,
            crf,
            save_metadata,
            trim_to_audio,
            save_output,
            prompt,
            extra_pnginfo,
            unique_id,
        )
