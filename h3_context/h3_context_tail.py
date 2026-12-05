"""Chunk-aligned H3 context-tail range helper, ported from LatentAnchor."""

from .h3_tail_common import context_video_steps


def tail_range(video, context_length):
    """Return (start_token, steps, frames) of the context tail of `video` [B,C,T,H,W]."""
    _, steps = context_video_steps(context_length)
    T = int(video.shape[2])
    if steps >= T:
        steps = T
    elif (T - steps) % 5 != 0:
        raise ValueError("h3_context_tail: source has %d tokens; a %d-token tail is not chunk-aligned "
                         "(H3 clips have 5k+2 tokens)" % (T, steps))
    k = (steps - 2) // 5
    frames = 5 + 17 * k if (steps - 2) % 5 == 0 else None
    return T - steps, steps, frames
