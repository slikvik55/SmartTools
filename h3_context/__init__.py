"""Self-contained H3 latent and streaming nodes ported from LatentAnchor.

Only SmartTools IDs are registered so both packs can be installed together.
"""

from .h3_context_refresh import SmartH3ExtractContextTail, SmartH3InsertContextTail
from .h3_continuation_anchor import SmartH3ContinuationAnchor
from .h3_latent_convert import SmartH3LatentToAV
from .h3_mc_core import SmartH3GeneratedAVMaskedContext
from .h3_mc_latent_io import SmartH3MotionContextLoadLatent, SmartH3MotionContextSaveLatent
from .h3_mc_streaming import SmartH3StreamAVExtensionsToVHS
from .h3_project_continuation import SmartH3ProjectContinuation
from .h3_project_video import SmartH3CombineLatentsToVideo, SmartH3ProjectClip
from .h3_ultimate_upscale import SmartH3UltimateUpscaleContinuation
from .h3_project_upscale import SmartH3ProjectUpscale
from .h3_upscale_benchmark import SmartH3UpscaleBenchmark
from .h3_chain_settings import SmartH3ChainSettings, register_routes as register_chain_settings_routes


NODE_CLASS_MAPPINGS = {
    "SmartH3ChainSettings": SmartH3ChainSettings,
    "SmartH3UpscaleBenchmark": SmartH3UpscaleBenchmark,
    "SmartH3ProjectUpscale": SmartH3ProjectUpscale,
    "SmartH3ProjectClip": SmartH3ProjectClip,
    "SmartH3CombineLatentsToVideo": SmartH3CombineLatentsToVideo,
    "SmartH3ProjectContinuation": SmartH3ProjectContinuation,
    "SmartH3UltimateUpscaleContinuation": SmartH3UltimateUpscaleContinuation,
    "SmartH3ContinuationAnchor": SmartH3ContinuationAnchor,
    "SmartH3LatentToAV": SmartH3LatentToAV,
    "SmartH3MotionContextLoadLatent": SmartH3MotionContextLoadLatent,
    "SmartH3MotionContextSaveLatent": SmartH3MotionContextSaveLatent,
    "SmartH3ExtractContextTail": SmartH3ExtractContextTail,
    "SmartH3InsertContextTail": SmartH3InsertContextTail,
    "SmartH3GeneratedAVMaskedContext": SmartH3GeneratedAVMaskedContext,
    "SmartH3StreamAVExtensionsToVHS": SmartH3StreamAVExtensionsToVHS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SmartH3ChainSettings": "Smart Chain Settings",
    "SmartH3UpscaleBenchmark": "Smart H3 Upscale Benchmark",
    "SmartH3ProjectUpscale": "Smart H3 Project Upscale",
    "SmartH3ProjectClip": "Smart Project Clip",
    "SmartH3CombineLatentsToVideo": "Smart Combine Latents To Video",
    "SmartH3ProjectContinuation": "Smart H3 Project Continuation",
    "SmartH3UltimateUpscaleContinuation": "Smart H3 Ultimate Upscale Continuation",
    "SmartH3ContinuationAnchor": "Smart H3 Continuation Anchor",
    "SmartH3LatentToAV": "Smart H3 Latent To AV",
    "SmartH3MotionContextLoadLatent": "Smart H3 Motion Context Load Latent",
    "SmartH3MotionContextSaveLatent": "Smart H3 Motion Context Save Latent",
    "SmartH3ExtractContextTail": "Smart H3 Extract Context Tail",
    "SmartH3InsertContextTail": "Smart H3 Insert Context Tail",
    "SmartH3GeneratedAVMaskedContext": "Smart H3 Generated AV Masked Context",
    "SmartH3StreamAVExtensionsToVHS": "Smart H3 Stream AV Extensions to VHS",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
