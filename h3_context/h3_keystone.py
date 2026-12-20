"""Same-shot first-frame conditioning adapted from Geiru Context Suite."""

# SPDX-License-Identifier: GPL-3.0-only
# Adapted from roycho87 and Geiru Context Suite contributors, clown_keyframe.py.
# https://github.com/roycho87/geiru_context_suite/blob/a4a74cc00c6555eeaeb22d85ffea6fd3bdcc04c3/clown_keyframe.py
# See LICENSE-GPL-3.0 in this folder.

import comfy.nested_tensor
import comfy.utils

from .h3_continuation_anchor import _prefix_length
from .h3_mc_core import _streams_from_latent


def apply_keystone(model, latent, reference, with_attention, balance):
    from comfy.patcher_extension import WrappersMP

    video, audio = _streams_from_latent(latent)
    source, _ = _streams_from_latent(reference)
    if source.shape[2] < 1 or source[:, :, :1].shape != video[:, :, :1].shape:
        raise ValueError("The Keystone source must match the target H3 video latent geometry.")
    held = _prefix_length(latent, video.shape) if "noise_mask" in latent else 0
    av_shapes = (video.shape, audio.shape)
    first = video[:, :, :1].clone()
    grafted = video.clone()
    grafted[:, :, :1] = source[:, :, :1].to(video)
    prepared = dict(latent, samples=comfy.nested_tensor.NestedTensor((grafted, audio)))

    def restore(executor, *args, **kwargs):
        sampled = executor(*args, **kwargs)
        nested = getattr(sampled, "is_nested", False)
        shapes = kwargs.get("latent_shapes") or av_shapes
        picture, sound = sampled.unbind() if nested else comfy.utils.unpack_latents(sampled, shapes)
        picture = picture.clone()
        picture[:, :, :1] = first.to(picture)
        if nested:
            return comfy.nested_tensor.NestedTensor((picture, sound))
        return comfy.utils.pack_latents((picture, sound))[0]

    patched = model.clone()
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "smart_h3_keystone_restore", restore)
    if with_attention and balance != 1:
        from .h3_keystone_attention import patch_keystone_attention

        # Internal fields expected by the adapted attention patch.
        attention_context = {"clown_keyframe_slots": [0], "geiru_held_latents": list(range(held))}
        patched, = patch_keystone_attention(patched, attention_context, balance)
    return patched, prepared
