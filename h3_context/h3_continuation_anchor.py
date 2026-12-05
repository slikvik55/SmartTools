"""Sampler-side scene anchoring for SmartTools' masked MiniMax H3 continuations."""

import torch

import comfy.nested_tensor
import comfy.utils

from . import h3_anchor_math as correction
from .h3_mc_core import _streams_from_latent


def _prefix_length(latent, shape):
    if "noise_mask" not in latent:
        raise ValueError("Connect the latent output of Smart H3 Generated AV Masked Context.")
    mask, _ = _streams_from_latent({"samples": latent["noise_mask"]})
    if mask.shape != (1, 1, *shape[2:]):
        raise ValueError("The continuation video mask must match its video latent.")
    tokens = mask[0, 0, :, 0, 0]
    prefix = int((tokens == 0).sum())
    expected = (torch.arange(shape[2], device=mask.device) >= prefix).view(1, 1, -1, 1, 1)
    if prefix < 2 or prefix >= shape[2] or not torch.all(mask == expected):
        raise ValueError("Expected a frozen video prefix followed by fully generated video tokens.")
    return prefix


class SmartH3ContinuationAnchor:
    CATEGORY = "slikvik/H3"
    FUNCTION = "patch"
    RETURN_TYPES = ("MODEL", "LATENT")
    RETURN_NAMES = ("model", "masked_latent")
    DESCRIPTION = "Anchor colour and texture during H3 continuation sampling to the first clip of the shot."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "masked_latent": ("LATENT", {"tooltip": "Latent to sample. Use the starter latent for clip 1 or the masked context for a continuation."}),
            "strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
            "mode": (["full", "contrast_only"], {"tooltip": "Full also anchors colour and exposure. Contrast only allows lighting changes."}),
        }, "optional": {
            "first_clip": ("LATENT", {"lazy": True, "tooltip": "Finished first clip's AV latent. Needed only when anchoring."}),
        }}

    def check_lazy_status(self, masked_latent, strength=0.7, **inputs):
        if (strength != 0 and masked_latent.get("noise_mask") is not None
                and "first_clip" in inputs and inputs["first_clip"] is None):
            return ["first_clip"]
        return []

    def patch(self, model, first_clip=None, masked_latent=None, strength=0.7, mode="full"):
        if strength == 0 or masked_latent.get("noise_mask") is None:
            return model, masked_latent
        if first_clip is None:
            raise ValueError("Connect the finished first clip's AV latent to first_clip for a masked continuation, or set strength to 0 to bypass.")
        root, _ = _streams_from_latent(first_clip)
        target, audio = _streams_from_latent(masked_latent)
        if (root.shape[:2] != (1, 24) or target.shape[:2] != (1, 24)
                or root.shape[-2:] != target.shape[-2:] or root.shape[2] < 2):
            raise ValueError("Use single-clip H3 AV latents at the same resolution for both inputs.")
        prefix = _prefix_length(masked_latent, target.shape)
        shapes = (target.shape, audio.shape)
        packed_length = target.numel() + audio.numel()
        process_in = model.get_model_object("latent_format").process_in
        start = max(0, root.shape[2] - correction.TAIL_ANCHOR_TOKENS)
        root_stats = correction.compute_phase_stats(process_in(root[:, :, start:].float()), start)
        tail_stats = correction.compute_carried_tail_stats(process_in(target[:, :, :prefix].float()))
        root_cache, tail_cache = {}, {}

        def anchor(args):
            prediction = args["denoised"]
            nested = getattr(prediction, "is_nested", False)
            if nested:
                video, sound = prediction.unbind()
                if video.shape != shapes[0] or sound.shape != shapes[1]:
                    raise ValueError("Sample the masked_latent output of this continuation anchor.")
            else:
                if prediction.shape != (1, 1, packed_length):
                    raise ValueError("Sample the masked_latent output of this continuation anchor.")
                video, sound = comfy.utils.unpack_latents(prediction, shapes)
            schedule = args["model_options"].get("transformer_options", {}).get("sample_sigmas")
            progress = 0.0
            if schedule is not None and len(schedule) > 2:
                sigma = args["sigma"].detach().float().flatten()[0]
                step = (schedule[:-1].double() - sigma.to(schedule.device)).abs().argmin().item()
                progress = step / (len(schedule) - 2)
            mean_weight, detail_weight = correction._schedule_weights(strength, progress)
            generated = correction._stabilize_video(
                video[:, :, prefix:],
                correction._stats_on_device(root_stats, video.device, root_cache),
                abs_offset=prefix, strength=detail_weight, mean_strength=mean_weight,
                match_mean=mode == "full", local_mean=True, same_shot=True,
                tail_stats=correction._stats_on_device(tail_stats, video.device, tail_cache),
                seam_feather=correction.SEAM_FEATHER_TOKENS, seam_ramp=correction.SEAM_RAMP_TOKENS,
                phase1_std_headroom=correction.PHASE1_STD_HEADROOM,
            )
            corrected = torch.cat((video[:, :, :prefix], generated), dim=2)
            if nested:
                return comfy.nested_tensor.NestedTensor((corrected, sound))
            return comfy.utils.pack_latents((corrected, sound))[0]

        patched = model.clone()
        patched.set_model_sampler_post_cfg_function(anchor, disable_cfg1_optimization=False)
        return patched, masked_latent
