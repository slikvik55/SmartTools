# Ported into SmartTools from ComfyUI-H3-LatentAnchor; supporting code is local.
# This file contains code ported from ComfyUI-H3-Motion-Context-MultiRef
# (https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef), itself a modified
# version of ComfyUI-H3-Motion-Context by NikoDemon80.
# Copyright (C) 2026 NikoDemon80 and contributors. Licensed under the GNU General Public
# License v3.0 (see LICENSE-GPL-3.0 in this folder).
#
# MODIFIED: extracted into a self-contained module (H3 Motion Context Save/Load Latent). Only the code these nodes
# need was kept; imports between the original pack's files were replaced with imports
# from this pack's own modules.

import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from threading import Lock
from fractions import Fraction
import torch
import comfy.nested_tensor
import comfy.utils
import folder_paths
import node_helpers
try:
    from safetensors.torch import load_file as _st_load, save_file as _st_save
except ImportError:  # ComfyUI always ships safetensors; belt and braces
    _st_load = _st_save = None
try:
    import torchaudio
except ImportError:
    torchaudio = None


_LOG = logging.getLogger("h3_motion_context")
_CLIP_COMMIT_LOCK = Lock()
PROJECT_ROOT = "SmartProjects"


def _save_latent_file(tensors, path, prompt_text=None, overlap=None, extra_metadata=None):
    """Finish serialization before replacing a clip slot, preserving it on failure.

    Replacing a directory entry also avoids opening an existing file for writing
    when a Windows reader permits replacement but denies in-place writes.
    """
    temporary_path = None
    try:
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".h3-latent-", suffix=".tmp", dir=os.path.dirname(path))
        os.close(descriptor)  # safetensors must open it itself, especially on Windows
        metadata = {"format": "h3_motion_context_av_v1"}
        if overlap is not None:
            metadata["smart_h3_overlap"] = json.dumps(overlap)
        if extra_metadata:
            metadata.update({key: json.dumps(value) for key, value in extra_metadata.items()})
        _st_save(tensors, temporary_path, metadata=metadata)
        with _CLIP_COMMIT_LOCK:
            if prompt_text is None:
                os.replace(temporary_path, path)
            else:
                sidecar = Path(path).with_suffix(".txt")
                with tempfile.TemporaryDirectory(prefix=".h3-prompt-", dir=sidecar.parent) as staging:
                    pending = Path(staging, "prompt")
                    backup = Path(staging, "previous")
                    pending.write_bytes(prompt_text.encode("utf-8"))
                    if sidecar.exists():
                        shutil.copyfile(sidecar, backup)
                    os.replace(pending, sidecar)
                    try:
                        os.replace(temporary_path, path)
                    except OSError:
                        if backup.exists():
                            os.replace(backup, sidecar)
                        else:
                            sidecar.unlink()
                        raise
    except Exception as error:
        raise RuntimeError(
            "Smart H3 Motion Context Save Latent could not save to '%s'. "
            "Check that the output folder is writable and the existing file is not "
            "read-only or locked by another application. Close any readers of that "
            "file, or use a different filename_prefix. The previous clip file, if "
            "present, was left unchanged. Original error: %s" % (path, error)
        ) from error
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _streams_from_latent(latent):
    """Unpack an H3 AV latent into its contained streams.

    NestedTensor.__getitem__ broadcasts the index into every contained
    tensor rather than selecting one, so samples[0] would strip the batch
    dimension off both streams. unbind() returns the pair.
    """
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(
            "h3_motion_context: expected a MiniMax H3 AV latent (a nested "
            "video/audio pair), got %r" % type(samples))
    if not parts:
        raise ValueError("h3_motion_context: AV latent contains no streams")
    return parts


def _resolve_latent_path(path, clip_index=0):
    """Turn the loader's path input into a concrete file.

    Accepts an absolute path, a path relative to ComfyUI's output folder,
    or a directory (in either form). For a directory:

      clip_index == 0   the NEWEST .safetensors inside is used. Simple,
                        but NOT retry-safe: re-rolling a clip loads the
                        rejected attempt's own save (see the node docs).
                        Its run counter also numbers ATTEMPTS, not clips.
      clip_index  > 0   exactly that clip's slot is loaded: clip 1 is
                        *_00001.safetensors. Auto-mode files carry a
                        trailing underscore (*_00001_.safetensors) and
                        are never matched, because their numbers count
                        runs and could hold a reject.
    """
    p = (path or "").strip().strip('"').strip("'")
    if not p:
        p = PROJECT_ROOT
    candidates = [p, os.path.join(folder_paths.get_output_directory(), p)]
    for c in candidates:
        if os.path.isfile(c):
            return c
        if os.path.isdir(c):
            idx = int(clip_index)
            if idx > 0:
                # indexed slots use the natural name: clip 2 lives in
                # *_00002.safetensors. Auto-mode files carry a trailing
                # underscore (*_00002_.safetensors) and are deliberately
                # NOT matched: their numbers count runs, not clips, so a
                # reject could be sitting in any of them.
                endings = ("_%05d.safetensors" % idx,
                           "_clip%03d.safetensors" % idx)  # older versions
                files = [os.path.join(c, f) for f in os.listdir(c)
                         if f.endswith(endings)]
                if not files:
                    near = [f for f in os.listdir(c)
                            if f.endswith("_%05d_.safetensors" % idx)]
                    hint = ""
                    if near:
                        hint = (" Found %s, which is an auto-numbered save "
                                "(trailing underscore = numbered by RUN, so "
                                "it may be a reject). If it really is clip "
                                "%d, rename it to drop the trailing "
                                "underscore: %s" %
                                (near[0], idx,
                                 near[0].replace("_%05d_" % idx,
                                                 "_%05d" % idx)))
                    raise FileNotFoundError(
                        "h3_motion_context: no saved latent for clip %d "
                        "(no *_%05d.safetensors in %s).%s"
                        % (idx, idx, c, hint))
            else:
                files = [os.path.join(c, f) for f in os.listdir(c)
                         if f.endswith(".safetensors")]
                if not files:
                    raise FileNotFoundError(
                        "h3_motion_context: no saved latents in %s. Run a "
                        "clip with the Save Latent node first." % c)
            return max(files, key=os.path.getmtime)
    raise FileNotFoundError(
        "h3_motion_context: %r is neither a file nor a folder (also tried "
        "relative to the ComfyUI output directory)." % p)


def _selected_latent_path(selected_latent):
    name = (selected_latent or "").strip()
    if not name:
        raise ValueError("h3_motion_context: select a latent file first.")
    root = os.path.realpath(folder_paths.get_input_directory())
    path = os.path.realpath(os.path.join(root, name))
    if os.path.commonpath([root, path]) != root or not os.path.isfile(path):
        raise FileNotFoundError("h3_motion_context: selected latent not found in the input folder: %s" % name)
    return path


class SmartH3MotionContextSaveLatent:
    """Save an H3 AV latent to disk so the NEXT run can load it.

    Wiring the sampler's output straight into context_latent is a cycle:
    the sampler would be consuming its own result. The latent that motion
    context needs is the PREVIOUS clip's, which lives in the previous run
    -- so it has to cross runs through disk, the same way the frames and
    audio already do. Stock Save/Load Latent can't serialise H3's nested
    video/audio pair; this saves the two streams side by side.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {
                    "tooltip": "The sampler's output latent (the same one "
                               "you wire into the decode nodes)."}),
                "filename_prefix": ("STRING", {
                    "default": f"{PROJECT_ROOT}/clip",
                    "tooltip": "Saved under the ComfyUI output folder. The "
                               "default keeps all chain latents in one "
                               "folder so the Load node can always pick "
                               "the newest."}),
                "clip_index": ("INT", {
                    "default": 0, "min": 0, "max": 9999,
                    "tooltip": "Which clip of the chain THIS is. Saves to "
                               "that clip's fixed slot, so a re-roll "
                               "overwrites its own reject instead of "
                               "stacking new files. Generating clip 2: "
                               "set 2 here and 1 on the Load node. 0 = "
                               "old behaviour, a new numbered file every "
                               "run (numbers count runs, not clips)."}),
            },
            "optional": {
                "prompt_text": ("STRING", {"forceInput": True,
                    "tooltip": "Connect the final prompt string to save a matching UTF-8 .txt file beside the latent."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("latent_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "slikvik/H3"
    DESCRIPTION = ("Save the sampler's AV latent so the next run's Motion "
                   "Context node can pin audio from it via the matching "
                   "Load node.")

    def save(self, latent, filename_prefix, clip_index=0, prompt_text=None):
        if _st_save is None:
            raise RuntimeError("h3_motion_context: safetensors is not "
                               "available; cannot save latents.")
        parts = _streams_from_latent(latent)
        if len(parts) < 2:
            raise ValueError(
                "h3_motion_context: latent has no audio stream; wire the "
                "sampler output of an H3 AV graph.")
        video = parts[0].cpu().contiguous()
        audio = parts[1].cpu().contiguous()
        folder, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        if int(clip_index) > 0:
            # fixed slot with the natural name: clip 2 -> *_00002. A
            # re-roll of this clip overwrites its own save, so rejects
            # never accumulate or get loaded later. Auto mode (below)
            # keeps a trailing underscore, which is what excludes its
            # run-numbered files from indexed loading.
            path = os.path.join(folder, "%s_%05d.safetensors"
                                % (filename, int(clip_index)))
        else:
            path = os.path.join(folder, "%s_%05d_.safetensors"
                                % (filename, counter))
        extra = {"smart_h3_anchor_clip": latent["smart_h3_anchor_clip"]} if "smart_h3_anchor_clip" in latent else {}
        _save_latent_file({"video": video, "audio": audio}, path, prompt_text,
                          latent.get("smart_h3_overlap"), extra)
        _LOG.info("h3_motion_context: saved AV latent to %s (video %s, "
                  "audio %s)", path, tuple(video.shape), tuple(audio.shape))
        return (path,)


class SmartH3MotionContextLoadLatent:
    """Load a saved H3 AV latent for the context_latent input.

    clip_index means exactly what it says: set it to the clip you want to
    CONTINUE FROM, and that clip's slot is loaded. Generating clip 2 from
    clip 1: Load node 1, Save node 2. Re-rolling clip 2 changes nothing --
    it reloads slot 1 and overwrites slot 2's reject. Accept, then bump
    both numbers.

    At 0 it loads the newest file in the folder instead. Simple, but NOT
    retry-safe: a re-roll's newest file is the rejected attempt's own
    save, so the retry gets conditioned on the audio you just rejected.

    The output is ONLY for the Motion Context node's context_latent input.
    It is not a decodable latent -- do not wire it into VAE decode.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_path": ("STRING", {
                    "default": PROJECT_ROOT,
                    "tooltip": "A saved latent file, or a folder (relative "
                               "paths resolve against the ComfyUI output "
                               "directory). Pointing at a specific FILE "
                               "always loads that file, ignoring "
                               "clip_index."}),
                "clip_index": ("INT", {
                    "default": 0, "min": 0, "max": 9999,
                    "tooltip": "The clip to CONTINUE FROM: that clip's "
                               "slot is loaded. Generating clip 2 from "
                               "clip 1: set 1 here and 2 on the Save "
                               "node. 0 = newest file in the folder "
                               "(NOT retry-safe: a re-roll loads its own "
                               "rejected audio)."}),
            },
            "optional": {
                "use_index": ("BOOLEAN", {"default": True, "label_on": "Yes", "label_off": "No",
                    "tooltip": "Use the path and clip index. Turn off to load the selected uploaded latent."}),
                "selected_latent": ("STRING", {"default": "", "tooltip": "Latent uploaded with Select Latent, relative to the ComfyUI input folder."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "slikvik/H3"
    DESCRIPTION = ("Load a latent saved by H3 Motion Context Save Latent, "
                   "for the context_latent input only.")

    @classmethod
    def IS_CHANGED(cls, latent_path, clip_index=0, use_index=True, selected_latent=""):
        # the path string stays constant while the file behind it changes
        # (newest save, or an overwritten slot), so cache on the resolved
        # file identity instead -- otherwise ComfyUI would happily serve
        # a stale latent forever
        try:
            p = _resolve_latent_path(latent_path, clip_index) if use_index else _selected_latent_path(selected_latent)
            stat = os.stat(p)
            return "%s:%d:%d" % (p, stat.st_mtime_ns, stat.st_size)
        except Exception:
            return float("NaN")  # unresolvable: never cache

    def load(self, latent_path, clip_index=0, use_index=True, selected_latent=""):
        if _st_load is None:
            raise RuntimeError("h3_motion_context: safetensors is not "
                               "available; cannot load latents.")
        path = _resolve_latent_path(latent_path, clip_index) if use_index else _selected_latent_path(selected_latent)
        data = _st_load(path)
        if "video" not in data or "audio" not in data:
            raise ValueError(
                "h3_motion_context: %s is not an h3_motion_context latent "
                "(missing video/audio streams). Was it saved by the stock "
                "Save Latent node instead?" % path)
        _LOG.info("h3_motion_context: loaded AV latent from %s", path)
        # a plain list, not a NestedTensor: only this repo's context_latent
        # input accepts it, which is the point -- it cannot be mistaken
        # for a decodable latent without failing loudly downstream
        # Own the storage: cached loaded latents must not keep a mapped clip file
        # alive when a subsequent run replaces that slot on Windows.
        return ({"samples": [data["video"].clone(), data["audio"].clone()]},)
