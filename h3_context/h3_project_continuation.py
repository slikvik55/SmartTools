"""Prepare one numbered H3 clip using the project's fixed Save Latent slots."""

from pathlib import Path, PureWindowsPath
import re

import folder_paths

from .h3_continuation_anchor import SmartH3ContinuationAnchor
from .h3_mc_core import SmartH3GeneratedAVMaskedContext
from .h3_mc_latent_io import SmartH3MotionContextLoadLatent


def _project_prefix(project_name):
    name = project_name.strip()
    if (not name or name.endswith(".") or PureWindowsPath(name).is_reserved()
            or re.search(r'[<>:"/\\|?*%\x00-\x1f]', name)):
        raise ValueError("Use a project name that is a single folder name, without paths or filename templates.")
    return f"h3_context/{name}/clip"


def _input_slots(clip_number, anchor_mode, strength):
    if not 1 <= clip_number <= 9999:
        raise ValueError("Clip number must be between 1 and 9999.")
    if clip_number == 1:
        return ()
    if clip_number > 2 and anchor_mode != "disabled" and strength > 0:
        return (clip_number - 1, 1)
    return (clip_number - 1,)


def _slot_path(prefix, index):
    return Path(folder_paths.get_output_directory()) / f"{prefix}_{index:05d}.safetensors"


class SmartH3ProjectContinuation:
    CATEGORY = "slikvik/H3"
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "LATENT", "INT", "STRING", "INT")
    RETURN_NAMES = ("model", "latent", "trim_frames", "filename_prefix", "clip_index")
    DESCRIPTION = "Render a numbered H3 clip using the previous saved clip for overlap and optional clip 1 anchoring."

    @classmethod
    def INPUT_TYPES(cls):
        mask = SmartH3GeneratedAVMaskedContext.INPUT_TYPES()["required"]
        anchor = SmartH3ContinuationAnchor.INPUT_TYPES()["required"]
        return {"required": {
            "model": ("MODEL",),
            "latent": mask["latent"],
            "project_name": ("STRING", {"default": "My Project", "tooltip": "Project folder under output/h3_context."}),
            "clip_number": ("INT", {"default": 1, "min": 1, "max": 9999,
                                    "tooltip": "Clip you are rendering. Start at 1 and increment after each accepted clip."}),
            "context_length": mask["context_length"],
            "audio_feather_ticks": mask["audio_feather_ticks"],
            "anchor_mode": (["full", "contrast_only", "disabled"], {
                "tooltip": "Full anchors colour and texture. Contrast only allows exposure changes. Disabled still uses the previous clip for overlap."}),
            "strength": anchor["strength"],
        }}

    @classmethod
    def IS_CHANGED(cls, project_name, clip_number, anchor_mode, strength, **kwargs):
        prefix = _project_prefix(project_name)
        stamps = []
        for index in _input_slots(clip_number, anchor_mode, strength):
            path = _slot_path(prefix, index)
            try:
                stat = path.stat()
            except OSError:
                return float("nan")
            stamps.append((str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size))
        return tuple(stamps)

    def prepare(self, model, latent, project_name, clip_number, context_length=39,
                audio_feather_ticks=8, anchor_mode="full", strength=0.7):
        prefix = _project_prefix(project_name)
        slots = _input_slots(clip_number, anchor_mode, strength)
        if not slots:
            return model, latent, 0, prefix, clip_number

        loader = SmartH3MotionContextLoadLatent()
        loaded = {}
        for index in slots:
            path = _slot_path(prefix, index)
            if not path.is_file():
                raise FileNotFoundError(f"Project '{project_name}' needs saved clip {index} to render clip "
                                        f"{clip_number}. Expected {path}.")
            loaded[index], = loader.load(str(path))

        masked, trim = SmartH3GeneratedAVMaskedContext().prepare(
            latent, loaded[clip_number - 1], context_length, audio_feather_ticks)
        if anchor_mode != "disabled" and strength > 0:
            model, masked = SmartH3ContinuationAnchor().patch(model, loaded[1], masked, strength, anchor_mode)
        return model, masked, trim, prefix, clip_number
