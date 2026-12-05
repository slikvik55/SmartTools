"""Sampler-side scene anchoring for SmartTools' masked MiniMax H3 continuations."""

import torch
import torch.nn.functional as F

import comfy.nested_tensor
import comfy.utils

from .h3_mc_core import _streams_from_latent


def _detail(video):
    """Spatial high-pass residual, calculated independently on each token."""
    planes = video.reshape(-1, 1, *video.shape[-2:])
    smooth = F.avg_pool2d(F.pad(planes, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return video - smooth.reshape_as(video)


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


def _phase_tokens(start, end, single):
    return [i for i in range(start, end) if (i % 5 == 0) == single]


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
        references = []
        for single in (True, False):
            generated = _phase_tokens(prefix, target.shape[2], single)
            if not generated:
                continue
            root_indices = _phase_tokens(max(0, root.shape[2] - 12), root.shape[2], single)
            reference = process_in(root[:, :, root_indices].float())
            seam_index = _phase_tokens(0, prefix, single)[-1]
            seam = process_in(target[:, :, seam_index:seam_index + 1].float())
            dims = (2, 3, 4)
            references.append((generated, reference.mean(dims, keepdim=True),
                               reference.std(dims, unbiased=False, keepdim=True),
                               _detail(reference).square().mean(dims, keepdim=True).sqrt(),
                               seam.mean(dims, keepdim=True)))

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
            corrected = video.clone()
            options = args["model_options"].get("transformer_options", {})
            schedule = options.get("sample_sigmas")
            weight = strength
            if schedule is not None and len(schedule) > 2:
                step = (schedule[:-1] - args["sigma"].flatten()[0].to(schedule)).abs().argmin()
                progress = step.to(video.device) / (len(schedule) - 2)
                weight = strength * (1 - 2 * (progress - 0.75).clamp(0, 0.25))
            for indices, mean, std, hf, seam in references:
                current = video[:, :, indices].float()
                token_mean = current.mean((3, 4), keepdim=True)
                centered = current - token_mean
                rms = centered.square().mean((2, 3, 4), keepdim=True).sqrt()
                capped = centered * (std.to(video.device) / rms.clamp_min(1e-6)).clamp(max=1)
                detail = _detail(capped)
                energy = detail.square().mean((2, 3, 4), keepdim=True).sqrt()
                damping = (1 - hf.to(video.device) / energy.clamp_min(1e-6)).clamp(min=0)
                capped -= damping * (detail - detail.mean((3, 4), keepdim=True))
                distance = (torch.tensor(indices, device=video.device) - prefix).view(1, 1, -1, 1, 1)
                fade = ((distance + 1) / 5).clamp(max=1)
                delta = fade * (capped - centered)
                if mode == "full":
                    goal = torch.lerp(seam.to(video.device), mean.to(video.device), (distance / 8).clamp(max=1))
                    delta += goal - token_mean
                corrected[:, :, indices] = (current + weight * delta).to(video.dtype)
            if nested:
                return comfy.nested_tensor.NestedTensor((corrected, sound))
            return comfy.utils.pack_latents((corrected, sound))[0]

        patched = model.clone()
        patched.set_model_sampler_post_cfg_function(anchor, disable_cfg1_optimization=False)
        return patched, masked_latent
