"""Project continuation for the temporal path of MMH3 Ultimate Upscale."""

from importlib import import_module

import comfy.model_management as memory
from comfy.nested_tensor import NestedTensor

from .h3_mc_core import SmartH3GeneratedAVMaskedContext
from .h3_mc_latent_io import SmartH3MotionContextLoadLatent
from .h3_keystone import apply_keystone
from .h3_project_continuation import (
    CLIP_NUMBER, PROJECT_NAME, SmartH3ProjectContinuation, _project_prefix, _slot_path,
)


def _ultimate_upscale():
    from nodes import NODE_CLASS_MAPPINGS

    node = NODE_CLASS_MAPPINGS.get("MMH3UltimateUpscale")
    if node is None:
        raise RuntimeError("Install and enable Comfyui-MMH3-UltimateUpscale to use this node.")
    backend = import_module(node.__module__)
    helpers = (
        "is_h3_av_latent", "normalize_minimax_refs", "compute_segments", "audio_range",
        "upscale_latent", "unload_upscale_model", "reanchor_conditioning",
        "anchor_conditioning", "sample_piece", "temporal_append",
    )
    if any(not callable(getattr(backend, name, None)) for name in helpers):
        raise RuntimeError("The installed MMH3 Ultimate Upscale has incompatible Python helpers.")
    return backend


class SmartH3UltimateUpscaleContinuation:
    CATEGORY = "slikvik/H3"
    FUNCTION = "refine"
    RETURN_TYPES = ("LATENT", "STRING", "INT")
    RETURN_NAMES = ("latent", "filename_prefix", "clip_index")
    DESCRIPTION = "Refine H3 AV with Ultimate Upscale temporal chunks. Preserve source overlap/release metadata when supplied, otherwise hold the previous refined clip's full 39-frame AV overlap."
    CONTEXT_FRAMES = 39

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "conditioning": ("CONDITIONING",),
            "latent": ("LATENT",),
            "noise": ("NOISE",),
            "sampler": ("SAMPLER",),
            "sigmas": ("SIGMAS",),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1}),
            "latent_upscale_param": ("H3_UPSCALE_PARAM",),
            "temporal_split_param": ("H3_TEMPORAL_PARAM",),
            "project_name": PROJECT_NAME,
            "clip_number": CLIP_NUMBER,
        }, "optional": {
            "negative": ("CONDITIONING",),
            "clip_mode": (["Disabled", "Keystone Attention"], {"default": "Disabled",
                "tooltip": "Anchor every refined chunk from clip 2 onward to refined clip 1."}),
            "keystone_balance": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 1000.0, "step": 0.5}),
        }}

    @classmethod
    def IS_CHANGED(cls, project_name, clip_number, clip_mode="Disabled", latent=None, **kwargs):
        latent = latent or {}
        return SmartH3ProjectContinuation.IS_CHANGED(
            project_name, clip_number, clip_mode, 0, anchor_clip=latent.get("smart_h3_anchor_clip", 1),
            context_length=latent.get("smart_h3_overlap", (cls.CONTEXT_FRAMES, 0))[0],
        )

    def refine(self, model, conditioning, latent, noise, sampler, sigmas, cfg,
               latent_upscale_param, temporal_split_param, project_name, clip_number,
               negative=None, clip_mode="Disabled", keystone_balance=10.0):
        prefix = _project_prefix(project_name)
        context_frames, drop_last = latent.get("smart_h3_overlap", (self.CONTEXT_FRAMES, 0))
        if (type(context_frames) is not int or type(drop_last) is not int
                or (context_frames, drop_last) != (0, 0) and (
                    context_frames < 5 or (context_frames - 5) % 17
                    or drop_last < 0 or drop_last % 17 or drop_last > context_frames - 5)):
            raise ValueError("Invalid source H3 overlap metadata.")
        anchor_clip = latent.get("smart_h3_anchor_clip", 1)
        previous = None
        reference = None
        if clip_number > 1 and context_frames:
            path = _slot_path(prefix, clip_number - 1)
            if not path.is_file():
                raise FileNotFoundError(f"Refine clip {clip_number - 1} first. Expected {path}.")
            previous, = SmartH3MotionContextLoadLatent().load(str(path))
            if clip_mode == "Keystone Attention":
                if type(anchor_clip) is not int or not 1 <= anchor_clip < clip_number:
                    raise ValueError("The refined appearance anchor must be an earlier clip.")
                if anchor_clip == clip_number - 1:
                    reference = previous
                else:
                    anchor_path = _slot_path(prefix, anchor_clip)
                    if not anchor_path.is_file():
                        raise FileNotFoundError(f"Refine anchor clip {anchor_clip} first for Keystone Attention. Expected {anchor_path}.")
                    reference, = SmartH3MotionContextLoadLatent().load(str(anchor_path))

        backend = _ultimate_upscale()
        samples = latent["samples"]
        if not backend.is_h3_av_latent(samples) or samples.tensors[0].shape[0] != 1:
            raise ValueError("Expected a single MiniMax H3 AV latent.")
        video, audio = samples.tensors
        held_steps = 2 + 5 * ((context_frames - 5 - drop_last) // 17) if context_frames else 0
        params = latent_upscale_param
        split = temporal_split_param
        bounds, _ = backend.compute_segments(video.shape[2], split["chunk_length"], split["temporal_overlap"])
        if previous is not None and len(bounds) > 1 and bounds[1][1] < context_frames:
            raise ValueError("Increase the chunk length or reduce the temporal overlap so chunk 2 starts after the source overlap.")

        conditioning = backend.normalize_minimax_refs(conditioning)
        learned = "model_name" in params
        keep_resident = learned and not params.get("offload_model", True)
        can_unload_model = hasattr(model, "clone_base_uuid")
        out_video = out_audio = None
        try:
            for index, (start, frame_start, end, frame_end) in enumerate(bounds):
                audio_start, audio_end = backend.audio_range(frame_start, frame_end)
                chunk_audio = audio[..., audio_start:audio_end].contiguous()
                if learned and not keep_resident and str(params["device"]) == "cuda" and can_unload_model:
                    memory.unload_model_and_clones(model, unload_additional_models=False)
                    memory.soft_empty_cache()
                chunk_video, _, _ = backend.upscale_latent(video[:, :, start:end].contiguous(), params)
                piece = {"samples": NestedTensor((chunk_video, chunk_audio))}
                locked_video = None
                if index == 0 and previous is not None:
                    piece, overlap = SmartH3GeneratedAVMaskedContext().prepare(
                        piece, previous, context_frames, audio_feather_ticks=0, drop_last=drop_last,
                    )
                    if overlap != context_frames:
                        raise ValueError("The previous refined clip and the first chunk must support the full source overlap.")
                    locked_video, chunk_audio = piece["samples"].tensors

                cond = backend.reanchor_conditioning(conditioning, frame_start, frame_end, chunk_video.shape[-2:])
                if index > 0:
                    cond = backend.anchor_conditioning(cond, out_video, frame_start, split["anchor_strength"])
                chunk_model = model
                if reference is not None:
                    chunk_model, piece = apply_keystone(model, piece, reference, True, keystone_balance)
                sampled = backend.sample_piece(piece, cond, chunk_model, noise, sampler, sigmas, negative, cfg)
                chunk_video = sampled.tensors[0]
                if locked_video is not None:
                    # Guarantee exact stored values even if a sampler does rounding on masked tokens.
                    chunk_video[:, :, :held_steps] = locked_video[:, :, :held_steps].to(chunk_video)
                out_video, out_audio = backend.temporal_append(
                    out_video, out_audio, chunk_video, chunk_audio, index, start, frame_start,
                )
        finally:
            if can_unload_model:
                memory.unload_model_and_clones(model, unload_additional_models=False)
                memory.soft_empty_cache()
            if keep_resident:
                backend.unload_upscale_model(params["model_name"], params["device"], params["precision"])

        result = {"samples": NestedTensor((out_video, out_audio))}
        if "smart_h3_overlap" in latent:
            result["smart_h3_overlap"] = (context_frames, drop_last)
        if "smart_h3_anchor_clip" in latent:
            result["smart_h3_anchor_clip"] = anchor_clip
        return result, prefix, clip_number
