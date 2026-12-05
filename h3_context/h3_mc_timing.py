# Ported into SmartTools from ComfyUI-H3-LatentAnchor; supporting code is local.
# This file contains code ported from ComfyUI-H3-Motion-Context-MultiRef
# (https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef), itself a modified
# version of ComfyUI-H3-Motion-Context by NikoDemon80.
# Copyright (C) 2026 NikoDemon80 and contributors. Licensed under the GNU General Public
# License v3.0 (see LICENSE-GPL-3.0 in this folder).
#
# MODIFIED: extracted into a self-contained module (H3 timing helpers). Only the code these nodes
# need was kept; imports between the original pack's files were replaced with imports
# from this pack's own modules.




FPS = 24


AUDIO_LATENT_HZ = 40


def largest_h3_video_run(frames: int) -> int:
    """Largest exact full-run video-VAE input <= frames: 5, 22, 39, ..."""
    n = int(frames)
    if n < 5:
        return 0
    return 5 + ((n - 5) // 17) * 17


def is_exact_av_boundary(frames: int) -> bool:
    """True when a 24-fps frame boundary is integral on H3's 40-Hz audio grid."""
    return (int(frames) * AUDIO_LATENT_HZ) % FPS == 0


def sample_boundary_from_frames(frame_position: int, sample_rate: int, fps: int = FPS) -> int:
    """Nearest PCM sample on the absolute video timeline for a frame boundary."""
    return int(round(int(frame_position) / float(fps) * int(sample_rate)))
