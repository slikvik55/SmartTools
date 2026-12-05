"""H3 latent converter ported from ComfyUI-H3-LatentAnchor.

Convert a loaded [video, audio] list into a standard ComfyUI H3 AV latent
for VAE Decode and VAE Decode Audio, using SmartTools' local helpers.
"""

from .h3_tail_common import _split, _rebuild


class SmartH3LatentToAV:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT", {"tooltip": "H3 Motion Context Load Latent output (or any H3 AV latent)."}),
        }}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "convert"
    CATEGORY = "slikvik/H3"
    DESCRIPTION = "Convert a loaded H3 latent into a standard AV latent for VAE Decode / VAE Decode Audio."

    def convert(self, latent):
        _, parts, kind = _split(latent)
        out = _rebuild(latent, parts, kind, "av_latent")
        out.pop("noise_mask", None)
        return (out,)
