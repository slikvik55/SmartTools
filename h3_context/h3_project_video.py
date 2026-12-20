"""Stream the accepted H3 clip slots of a project to a single video."""

import json
import os
import re
import tempfile
from pathlib import Path

from safetensors import safe_open

from . import h3_mc_streaming as stream
from .h3_project_continuation import CLIP_NUMBER, PROJECT_CONTEXT, PROJECT_NAME, _project_prefix, _slot_path


def _project_clips(project_name):
    folder = _slot_path(_project_prefix(project_name), 1).parent
    paths = sorted(path for path in folder.glob("clip_*.safetensors")
                   if re.fullmatch(r"clip_[0-9]{5}\.safetensors", path.name) and path.is_file())
    if not paths:
        raise FileNotFoundError(f"No numbered H3 clips in {folder}. Save a project clip first.")
    return paths


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _reference_path(slot):
    return slot.with_name(f"{slot.stem}_reference.mp4")


class SmartH3ProjectClip:
    CATEGORY = "slikvik/H3"
    FUNCTION = "load"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    DESCRIPTION = "Load the previous clip's project reference video as images for Smart H3 LLM."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"project_name": PROJECT_NAME, "clip_number": CLIP_NUMBER},
            "optional": {"max_frames": ("INT", {
                "default": 0, "min": 0, "max": 2147483647,
                "tooltip": "0 keeps all frames. 1 picks the middle frame. Higher limits sample evenly from first to last.",
            }), "context_length": ("INT", {"default": 39, "min": 0, "max": 9999,
                "tooltip": "0 skips the previous clip reference for a clean scene cut."})},
        }

    @staticmethod
    def _previous_path(project_name, clip_number):
        if not 1 <= clip_number <= 9999:
            raise ValueError("Clip number must be between 1 and 9999.")
        return _reference_path(_slot_path(_project_prefix(project_name), clip_number - 1))

    @classmethod
    def IS_CHANGED(cls, project_name, clip_number, max_frames=0, context_length=39):
        if clip_number == 1 or context_length == 0:
            return False
        if project_name is None or clip_number is None:
            return float("nan")
        path = cls._previous_path(project_name, clip_number)
        try:
            return _stamp(path), max_frames
        except OSError:
            return float("nan")

    def load(self, project_name, clip_number, max_frames=0, context_length=39):
        if clip_number == 1 or context_length == 0:
            return (None,)
        path = self._previous_path(project_name, clip_number)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing reference for clip {clip_number - 1}: {path}. "
                "Enable Save Reference Clip when rendering that clip."
            )
        from ..SmartLoadVideo import SmartLoadVideo

        images, *_ = SmartLoadVideo().load_video(video="", video_path=str(path))
        if 0 < max_frames < len(images):
            from ..SmartLLM import _even_frame_indices

            images = images[_even_frame_indices(len(images), max_frames)]
        return (images,)


def _save_reference_clip(video_vae, audio_vae, slot):
    """Decode only the current clip and encode its final two seconds."""
    from ..SmartSaveVideo import encode_video

    stamp = _stamp(slot)
    with safe_open(str(slot), framework="pt", device="cpu") as file:
        video, audio_latent = stream._streams_from_latent(
            {"samples": (file.get_tensor("video"), file.get_tensor("audio"))})
    frames = stream._decode_h3_video_cpu(video_vae, video)
    frame_count = len(frames)
    count = min(48, frame_count)
    audio = stream._assemble_av_audio(
        audio_vae, "generated", frame_count, audio_latent, None, (), (), ())
    start = stream.sample_boundary_from_frames(frame_count - count, audio["sample_rate"], stream.FPS)
    audio["waveform"] = audio["waveform"][..., start:]
    reference = _reference_path(slot)
    with tempfile.TemporaryDirectory(prefix=".h3-reference-", dir=reference.parent) as staging:
        pending, _ = encode_video(
            images=frames[-count:], frame_rate=int(stream.FPS), loop_count=0,
            filename_prefix="reference", format_name="h264-mp4", pingpong=False,
            output_dir=staging, audio=audio, inc_audio=True, pix_fmt="yuv420p",
            crf=19, save_metadata=False, trim_to_audio=False,
        )
        if _stamp(slot) != stamp:
            raise RuntimeError(f"{slot} changed during reference encoding. Queue the clip again.")
        os.replace(pending, reference)


class SmartH3CombineLatentsToVideo:
    CATEGORY = "slikvik/H3"
    FUNCTION = "combine"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_NODE = True
    HAS_INTERMEDIATE_OUTPUT = True
    DESCRIPTION = "Combine numbered project latents into a working video for Smart Save Video."

    @classmethod
    def INPUT_TYPES(cls):
        legacy = stream.SmartH3StreamAVExtensionsToVHS.INPUT_TYPES()
        required = {key: ("VAE", {"lazy": True}) for key in ("video_vae", "audio_vae")}
        required["project_name"] = PROJECT_NAME
        required["context_frames"] = PROJECT_CONTEXT
        required["video_overlap_frames"] = legacy["required"]["video_overlap_frames"]
        encoding = stream._encoding_inputs("combined", True)
        required.update({key: encoding[key] for key in ("pix_fmt", "crf", "save_metadata", "trim_to_audio")})
        optional = {key: legacy["optional"][key] for key in ("colour_anchor", "colour_strength")}
        optional["enabled"] = ("BOOLEAN", {"default": True, "tooltip": "Enable on the final pass to combine the saved project clips."})
        optional["saved_latent_path"] = ("STRING", {"forceInput": True, "tooltip": "Connect Save Latent's latent_path to wait for the current clip to finish saving."})
        optional["save_reference_clip"] = ("BOOLEAN", {"default": False,
            "tooltip": "Save the current clip's last 48 frames and audio on each workflow pass. Requires saved_latent_path."})
        return {"required": required, "optional": optional, "hidden": legacy["hidden"]}

    def check_lazy_status(self, video_vae, audio_vae, enabled=True, save_reference_clip=False, **kwargs):
        if not (enabled or save_reference_clip):
            return []
        return [key for key, value in (("video_vae", video_vae), ("audio_vae", audio_vae)) if value is None]

    @classmethod
    def IS_CHANGED(cls, project_name, enabled=True, saved_latent_path=None, save_reference_clip=False, **kwargs):
        if save_reference_clip:
            return float("nan")
        if enabled is False:
            return False
        # Combine now supplies an empty path in place of the Save Latent link.
        # Rebuild even if the previous temp preview has since been removed.
        if project_name is None or saved_latent_path == "":
            return float("nan")
        try:
            return tuple((path.name, _stamp(path)) for path in _project_clips(project_name))
        except OSError:
            return float("nan")

    def combine(self, video_vae, audio_vae, project_name, context_frames=39, video_overlap_frames=39,
                pix_fmt="yuv420p", crf=19, save_metadata=False,
                trim_to_audio=True, colour_anchor=False, colour_strength=1.0,
                prompt=None, extra_pnginfo=None, unique_id=None, enabled=True, saved_latent_path=None,
                save_reference_clip=False):
        if save_reference_clip:
            if not saved_latent_path:
                raise ValueError("Connect Save Latent's latent_path to saved_latent_path to save a reference clip.")
            slot = Path(saved_latent_path).resolve()
            project = _slot_path(_project_prefix(project_name), 1).parent.resolve()
            if slot.parent != project or not re.fullmatch(r"clip_[0-9]{5}\.safetensors", slot.name):
                raise ValueError(f"Saved latent {saved_latent_path!r} is outside the numbered clip slots for project {project_name!r}.")
            _save_reference_clip(video_vae, audio_vae, slot)
        if not enabled:
            return ("",)
        paths = _project_clips(project_name)
        if saved_latent_path and Path(saved_latent_path).resolve() not in {path.resolve() for path in paths}:
            raise ValueError(f"Saved latent {saved_latent_path!r} is outside the numbered clip slots for project {project_name!r}.")
        stamps = [_stamp(path) for path in paths]
        raw = []
        saved_overlaps = []
        resolution = None
        for path in paths:
            with safe_open(str(path), framework="pt", device="cpu") as file:
                if not {"audio", "video"}.issubset(file.keys()):
                    raise ValueError(f"{path} is missing an H3 video or audio latent.")
                shape = file.get_slice("video").get_shape()
                if len(shape) not in (4, 5) or (resolution and shape[-2:] != resolution):
                    raise ValueError(f"Incompatible video latent shape {shape} in {path}.")
                resolution = shape[-2:]
                raw.append(stream._pixel_frames(shape[-3]))
                saved_overlap = (file.metadata() or {}).get("smart_h3_overlap")
                saved_overlaps.append(json.loads(saved_overlap) if saved_overlap else None)

        def read(index, key):
            path = paths[index]
            with safe_open(str(path), framework="pt", device="cpu") as file:
                if _stamp(path) != stamps[index]:
                    raise RuntimeError(f"{path} changed during assembly. Queue the combine again.")
                tensor = file.get_tensor(key)
                rank = 5 if key == "video" else 4
                if tensor.ndim == rank - 1:
                    tensor = tensor.unsqueeze(0)
                if tensor.ndim != rank:
                    raise ValueError(f"Invalid {key} latent shape in {path}.")
                return tensor

        contexts = [0] * len(raw)
        releases = [0] * len(raw)
        for i in range(1, len(raw)):
            if saved_overlaps[i] is not None:
                context, released = saved_overlaps[i]
                if (type(context) is not int or type(released) is not int
                        or (context, released) != (0, 0) and (
                            context < 5 or (context - 5) % 17 or released < 0
                            or released > context - 5 or released % 17
                            or context >= min(raw[i - 1], raw[i]))):
                    raise ValueError(f"Invalid saved overlap on {paths[i].name}.")
                contexts[i], releases[i] = context, released
            elif context_frames:
                contexts[i] = stream._snap_av_context_length(
                    context_frames, raw[i - 1], raw[i], allow_short_context=True)
        audio = stream._assemble_av_audio(
            audio_vae, "generated", raw[0], read(0, "audio"), None,
            ((None, read(i, "audio")) for i in range(1, len(paths))), raw[1:], contexts[1:])

        def frames():
            videos = (read(i, "video") for i in range(len(paths)))
            decoded = stream._generated_frame_generator(
                video_vae, videos, raw, contexts, video_overlap_frames, "Smart Combine Latents To Video", releases)
            if colour_anchor:
                joins = [join - release for join, release in zip(stream.join_positions(raw, contexts), releases[1:])]
                return stream.SeamColourCorrector(
                    joins,
                    overlaps=stream._seam_overlaps(raw, contexts, video_overlap_frames, releases)[1:],
                    strength=colour_strength).stream(decoded)
            return decoded

        prefix = _project_prefix(project_name).rsplit("/", 1)[0] + "/combined"
        frame_count = sum(raw) - sum(contexts)
        result = stream._encode_stream(
            stream._OneShotFrameSequence(frame_count, frames), audio, prefix,
            pix_fmt, crf, save_metadata, trim_to_audio, True, prompt, extra_pnginfo, unique_id)
        return (result["result"][0][1][-1],)
