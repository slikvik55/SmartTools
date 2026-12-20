"""Refine a saved H3 project in clip order with bounded latent memory."""

import json
import logging
import re
from pathlib import Path
from threading import Lock

import comfy.model_management as memory
import comfy.utils
from safetensors import safe_open

from .h3_latent_convert import SmartH3LatentToAV
from .h3_mc_latent_io import SmartH3MotionContextLoadLatent, SmartH3MotionContextSaveLatent
from .h3_project_continuation import PROJECT_NAME, _project_prefix, _slot_path
from .h3_project_video import _stamp
from .h3_ultimate_upscale import SmartH3UltimateUpscaleContinuation


_BATCH_LOCK = Lock()


def _completed_clip(path, source, params):
    if not path.is_file() or path.stat().st_mtime_ns < source.stat().st_mtime_ns:
        return False
    try:
        with safe_open(str(source), framework="pt", device="cpu") as original, safe_open(
            str(path), framework="pt", device="cpu",
        ) as saved:
            original_overlap = json.loads((original.metadata() or {}).get("smart_h3_overlap", "null"))
            saved_overlap = json.loads((saved.metadata() or {}).get("smart_h3_overlap", "null"))
            if original_overlap != saved_overlap:
                return False
            if (original.metadata() or {}).get("smart_h3_anchor_clip") != (saved.metadata() or {}).get("smart_h3_anchor_clip"):
                return False
            video = saved.get_slice("video").get_shape()
            audio = saved.get_slice("audio").get_shape()
            expected_video = list(original.get_slice("video").get_shape())
            expected_video[-2:] = [params["height"] // 16, params["width"] // 16]
            return video == expected_video and audio == original.get_slice("audio").get_shape()
    except Exception:
        logging.warning("H3 project upscale: incomplete or unreadable saved clip %s", path)
        return False


def _source_clips(source_project):
    folder = Path(source_project.strip().strip('"')).expanduser()
    if not folder.is_dir():
        folder = _slot_path(_project_prefix(source_project), 1).parent
    paths = sorted(p for p in folder.glob("clip_*.safetensors")
                   if re.fullmatch(r"clip_[0-9]{5}\.safetensors", p.name) and p.is_file())
    if not paths:
        raise FileNotFoundError(f"No numbered H3 project latents in {folder}.")
    expected = [f"clip_{i:05d}.safetensors" for i in range(1, len(paths) + 1)]
    if [p.name for p in paths] != expected:
        raise ValueError("Source clips must be numbered consecutively from clip_00001.safetensors.")
    return paths


class SmartH3ProjectUpscale:
    CATEGORY = "slikvik/H3"
    FUNCTION = "upscale"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("project_name", "saved_latent_path")
    OUTPUT_NODE = True
    DESCRIPTION = "Upscale saved clips in order, preserving their recorded overlap and released frames and anchoring appearance to refined clip 1. Defaults to a fully locked 39-frame overlap for clips without release metadata."

    @classmethod
    def INPUT_TYPES(cls):
        inputs = SmartH3UltimateUpscaleContinuation.INPUT_TYPES()
        required = {k: v for k, v in inputs["required"].items()
                    if k not in ("latent", "project_name", "clip_number")}
        required["source_project"] = ("STRING", {"default": "My Project",
            "tooltip": "First-pass project name under output/SmartProjects, or the full folder path containing clip_00001.safetensors."})
        required["project_name"] = PROJECT_NAME
        optional = dict(inputs["optional"])
        optional["clip_mode"] = (["Disabled", "Keystone Attention"], {"default": "Keystone Attention"})
        optional["resume"] = ("BOOLEAN", {"default": True,
            "tooltip": "Continue after completed output clips. Keep the same source, models, prompt and settings. Turn off to rebuild the whole project."})
        return {"required": required, "optional": optional}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def upscale(self, source_project, project_name, resume=True, **settings):
        paths = _source_clips(source_project)
        prefix = _project_prefix(project_name)
        destination = _slot_path(prefix, 1).parent.resolve()
        if destination == paths[0].parent.resolve():
            raise ValueError("Choose a separate output project for the refined latents.")
        extra = [p for p in destination.glob("clip_*.safetensors")
                 if re.fullmatch(r"clip_[0-9]{5}\.safetensors", p.name) and p.name not in {s.name for s in paths}]
        if extra:
            raise ValueError("The output project contains extra numbered clips. Choose a new output project.")
        stamps = [_stamp(p) for p in paths]
        settings.setdefault("clip_mode", "Keystone Attention")
        if not _BATCH_LOCK.acquire(blocking=False):
            raise RuntimeError("Another H3 project upscale is running. Wait for it to finish.")
        try:
            progress = comfy.utils.ProgressBar(len(paths))
            continuing = resume
            saved = None
            for index, (path, stamp) in enumerate(zip(paths, stamps), 1):
                memory.throw_exception_if_processing_interrupted()
                if _stamp(path) != stamp:
                    raise RuntimeError(f"Source clip changed during upscale: {path}.")
                output = _slot_path(prefix, index)
                if continuing and _completed_clip(output, path, settings["latent_upscale_param"]):
                    saved = str(output)
                    logging.info("H3 project upscale: keeping completed clip %d of %d", index, len(paths))
                    progress.update(1)
                    continue
                # A later saved clip depends on every preceding refined overlap.
                continuing = False
                logging.info("H3 project upscale: clip %d of %d", index, len(paths))
                loaded, = SmartH3MotionContextLoadLatent().load(str(path))
                latent, = SmartH3LatentToAV().convert(loaded)
                with safe_open(str(path), framework="pt", device="cpu") as source:
                    metadata = source.metadata() or {}
                for key in ("smart_h3_overlap", "smart_h3_anchor_clip"):
                    if key in metadata:
                        latent[key] = json.loads(metadata[key])
                del loaded
                refined, _, _ = SmartH3UltimateUpscaleContinuation().refine(
                    latent=latent, project_name=project_name, clip_number=index, **settings)
                if _stamp(path) != stamp:
                    raise RuntimeError(f"Source clip changed during upscale: {path}.")
                saved, = SmartH3MotionContextSaveLatent().save(refined, prefix, index)
                del latent, refined
                progress.update(1)
            if any(_stamp(p) != stamp for p, stamp in zip(paths, stamps)):
                raise RuntimeError("The source project changed during upscale. Run the project again.")
            return project_name, saved
        finally:
            _BATCH_LOCK.release()
