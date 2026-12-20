"""Prepare one numbered H3 clip using the project's fixed Save Latent slots."""

from pathlib import Path, PureWindowsPath
import re

import folder_paths

from .h3_continuation_anchor import SmartH3ContinuationAnchor
from .h3_keystone import apply_keystone
from .h3_mc_core import SmartH3GeneratedAVMaskedContext
from .h3_mc_latent_io import PROJECT_ROOT, SmartH3MotionContextLoadLatent


PROJECT_NAME = ("STRING", {"default": "My Project", "tooltip": f"Project folder under output/{PROJECT_ROOT}."})
CLIP_NUMBER = ("INT", {"default": 1, "min": 1, "max": 9999,
                       "tooltip": "Clip you are rendering. Start at 1 and increment after each accepted clip."})
PROJECT_CONTEXT = ("INT", {"default": 39, "min": 0, "max": 9999,
                           "tooltip": "Use the same frame count in Project Continuation and Combine. "
                                      "0 edits each clip independently and joins the full clips end to end. "
                                      "5 and 22 frames use 8 and 37 audio ticks. "
                                      "39 (default), 90, 141, ... align exactly with audio."})
CLIP_MODES = ("Keystone", "Keystone Attention", "Full Anchor", "Contrast Only", "Disabled")
LATENT_ANCHOR_MODES = {"Full Anchor": "full", "Contrast Only": "contrast_only"}
LEGACY_MODES = {"full": "Full Anchor", "contrast_only": "Contrast Only", "disabled": "Disabled"}


def _project_prefix(project_name):
    name = project_name.strip()
    if (not name or name.endswith(".") or PureWindowsPath(name).is_reserved()
            or re.search(r'[<>:"/\\|?*%\x00-\x1f]', name)):
        raise ValueError("Use a project name that is a single folder name, without paths or filename templates.")
    return f"{PROJECT_ROOT}/{name}/clip"


def _uses_anchor(clip_mode, strength):
    return clip_mode in CLIP_MODES[:2] or (clip_mode in LATENT_ANCHOR_MODES and strength > 0)


def _input_slots(clip_number, clip_mode, strength, anchor_clip, context_length):
    if not 1 <= clip_number <= 9999:
        raise ValueError("Clip number must be between 1 and 9999.")
    if clip_number == 1 or context_length == 0:
        return ()
    if _uses_anchor(clip_mode, strength):
        if not 1 <= anchor_clip < clip_number:
            raise ValueError(f"Choose an anchor_clip between 1 and {clip_number - 1} for clip {clip_number}.")
        if anchor_clip != clip_number - 1:
            return (clip_number - 1, anchor_clip)
    return (clip_number - 1,)


def _slot_path(prefix, index):
    return Path(folder_paths.get_output_directory()) / f"{prefix}_{index:05d}.safetensors"


class SmartH3ProjectContinuation:
    CATEGORY = "slikvik/H3"
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "LATENT", "INT", "STRING", "INT")
    RETURN_NAMES = ("model", "latent", "trim_frames", "filename_prefix", "clip_index")
    DESCRIPTION = "Continue motion from the previous saved clip and optionally anchor appearance to an earlier clip in the project."

    @classmethod
    def INPUT_TYPES(cls):
        mask = SmartH3GeneratedAVMaskedContext.INPUT_TYPES()["required"]
        anchor = SmartH3ContinuationAnchor.INPUT_TYPES()["required"]
        return {"required": {
            "model": ("MODEL",),
            "latent": mask["latent"],
            "project_name": PROJECT_NAME,
            "clip_number": CLIP_NUMBER,
            "context_length": PROJECT_CONTEXT,
            "audio_feather_ticks": mask["audio_feather_ticks"],
            "clip_mode": (list(CLIP_MODES), {"default": "Full Anchor",
                "tooltip": "Keystone modes use Geiru's clean first frame. Full Anchor and Contrast Only use SmartTools latent statistics."}),
            "strength": anchor["strength"],
        }, "optional": {
            "anchor_clip": ("INT", {"default": 1, "min": 1, "max": 9999,
                                    "tooltip": "Earlier saved project clip. Keystone reads its first frame. SmartTools anchor modes read its tail."}),
            "drop_last": ("INT", {"default": 0, "min": 0, "max": 9996, "step": 17,
                                    "tooltip": "Regenerate this many video frames at the end of the overlap. Combine reads the saved release per clip."}),
            "keystone_balance": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 1000.0, "step": 0.5,
                                            "tooltip": "Attention balance in Keystone Attention mode. 1 gives Keystone alone."}),
        }}

    @classmethod
    def IS_CHANGED(cls, project_name, clip_number, clip_mode, strength, anchor_clip=1, context_length=39, **kwargs):
        prefix = _project_prefix(project_name)
        stamps = []
        for index in _input_slots(clip_number, LEGACY_MODES.get(clip_mode, clip_mode), strength, anchor_clip, context_length):
            path = _slot_path(prefix, index)
            try:
                stat = path.stat()
            except OSError:
                return float("nan")
            stamps.append((str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size))
        return tuple(stamps)

    def prepare(self, model, latent, project_name, clip_number, context_length=39,
                audio_feather_ticks=8, clip_mode="Full Anchor", strength=0.7, anchor_clip=1,
                drop_last=0, keystone_balance=10.0, chain_settings=None, *, anchor_mode=None):
        # Retain the retired keyword for older API payloads; it has no effect.
        prefix = _project_prefix(project_name)
        clip_mode = LEGACY_MODES.get(anchor_mode or clip_mode, clip_mode)
        slots = _input_slots(clip_number, clip_mode, strength, anchor_clip, context_length)
        if not slots:
            if context_length == 0:
                latent = dict(latent, smart_h3_overlap=(0, 0), smart_h3_anchor_clip=clip_number)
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
            latent, loaded[clip_number - 1], context_length, audio_feather_ticks,
            allow_short_context=True, drop_last=drop_last)
        if _uses_anchor(clip_mode, strength):
            reference = loaded[anchor_clip]
            if clip_mode in LATENT_ANCHOR_MODES:
                model, masked = SmartH3ContinuationAnchor().patch(
                    model, reference, masked, strength, LATENT_ANCHOR_MODES[clip_mode])
            else:
                model, masked = apply_keystone(model, masked, reference, clip_mode == "Keystone Attention", keystone_balance)
        masked["smart_h3_overlap"] = (trim, drop_last)
        masked["smart_h3_anchor_clip"] = anchor_clip
        return model, masked, trim, prefix, clip_number
