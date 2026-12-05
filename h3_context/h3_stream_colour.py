# Ported into SmartTools from ComfyUI-H3-LatentAnchor; supporting code is local.
"""Seam-measured colour drift correction for the final H3 frame stream.

H3 chains drift in steps, one per hop: each new clip comes out slightly desaturated, slightly
compressed in lightness and slightly tinted compared with the clip before it, and stays constant
within the clip (measured with a test card). Right at a join the scene is continuous, so comparing
the frames just before a join with the frames just after it measures that hop's step directly,
without content changes getting in the way.

Per join (measured as close to the seam as possible, so motion has little time to change the picture):
  before   the `window` frames just before the join (the crossfade there blends two copies of the same
           frames, so it still shows the previous clip)
  after    `window` frames starting `settle` frames after the join
  align    each "after" frame is paired with a "before" frame and lined up with it (phase correlation),
           so only the part of the picture both frames show is compared: camera moves don't count
  step     per LAB channel, after = k * before + c over the shared area (k from the spread ratio, c from
           the means; for a and b the scaling pivots on neutral grey, so k < 1 is desaturation). Fitted
           robustly: the pixels that disagree most with a first fit (things that moved, like a person
           walking) are set aside and the fit is repeated on the rest.
The steps are compounded into the total drift so far, and every frame of the new clip gets the
inverse, (seen - c) / k, scaled by `strength`. The correction moves to its new value over the
`settle` frames after the join, where the drift steps.

A join is skipped (and logged) when the colour distribution changes too much between the two windows,
e.g. a cut right at the join, because then the colour difference isn't drift. Motion (pans, people
moving) keeps the overall colour distribution, so it doesn't trip this check; the threshold is
calibrated on real H3 cuts (0.075-0.205) and motion (below 0.05). Each step is also limited, so one
bad measurement can't do much harm. Frames are held back only around joins (window + settle frames),
so memory use stays small.
"""

import logging
from collections import deque

import torch
import torch.nn.functional as F

from .h3_tail_common import rgb_to_lab, lab_to_rgb

_LOG = logging.getLogger("h3_stream_colour")

_STAT_STRIDE = 4          # measure on 4x4-block averages; correct every pixel
_HIST_BINS = 16
_HIST_RANGES = ((0.0, 100.0), (-60.0, 60.0), (-60.0, 60.0))
_MAX_COLOUR_CHANGE = 0.07 # colour-distribution change (0..1) above which a join is skipped as a cut
_K_LIMITS = (0.92, 1.08)  # per-step limits on the scale factors (a measured hop was ~0.97-0.99)
_C_LIMIT = 3.0            # per-step limit on the shift, in LAB units (a measured hop was ~0.1-1)
_ROBUST_ROUNDS = 2        # refits after setting aside the worst-fitting pixels (moving things)
_ROBUST_DROP = 0.2        # share of pixels set aside each round


def _device():
    try:
        import comfy.model_management
        return comfy.model_management.get_torch_device()
    except Exception:
        return torch.device("cpu")


def join_positions(clip_frames, contexts):
    """Output frame index where each clip after the first starts its new content."""
    joins, pos = [], int(clip_frames[0])
    for i in range(1, len(clip_frames)):
        joins.append(pos)
        pos += int(clip_frames[i]) - int(contexts[i])
    return joins


class SeamColourCorrector:
    def __init__(self, joins, overlaps=None, strength=1.0, fps=24.0, window_seconds=0.25,
                 settle_seconds=0.08, device=None):
        self.joins = [int(j) for j in joins]
        self.overlaps = [int(o) for o in (overlaps or [0] * len(self.joins))]
        self.strength = float(strength)
        self.fps = float(fps)
        self.window = max(2, int(round(window_seconds * fps)))
        self.settle = max(1, int(round(settle_seconds * fps)))
        self.device = device or _device()
        self.k = torch.ones(3, dtype=torch.float64)       # total drift so far: seen = k * true + c
        self.c = torch.zeros(3, dtype=torch.float64)
        self.log = []                                     # one line per join

    # -- measurements
    def _stats(self, frame):
        """A small LAB copy of the frame (every 4th pixel) plus its colour histogram."""
        lab = rgb_to_lab(frame[..., :3].to(self.device, torch.float32), torch.float32)
        # average 4x4 blocks (not every 4th pixel): a smooth copy aligns cleanly under sub-pixel motion
        small = F.avg_pool2d(lab.permute(2, 0, 1).unsqueeze(0), _STAT_STRIDE)[0].permute(1, 2, 0).contiguous()
        px = small.reshape(-1, 3)
        hist = []
        for ch, (lo, hi) in enumerate(_HIST_RANGES):
            h = torch.histc(px[:, ch].clamp(lo, hi), _HIST_BINS, lo, hi)
            hist.append(h / h.sum().clamp(min=1))
        return small.cpu(), torch.stack(hist).to(torch.float64).cpu()

    @staticmethod
    def _shift(a, b):
        """Integer (dy, dx) such that b[y, x] ~ a[y - dy, x - dx], by phase correlation on lightness."""
        la, lb = a[..., 0].to(torch.float64), b[..., 0].to(torch.float64)
        h, w = la.shape
        win = torch.hann_window(h, dtype=torch.float64).view(-1, 1) * torch.hann_window(w, dtype=torch.float64).view(1, -1)
        fa = torch.fft.fft2((la - la.mean()) * win)
        fb = torch.fft.fft2((lb - lb.mean()) * win)
        r = fb * fa.conj()
        r = r / r.abs().clamp(min=1e-12)
        corr = torch.fft.ifft2(r).real
        idx = int(corr.argmax())
        dy, dx = divmod(idx, w)
        if dy > h // 2:
            dy -= h
        if dx > w // 2:
            dx -= w
        return dy, dx

    @staticmethod
    def _overlap(a, b, dy, dx):
        """The parts of a and b showing the same content after b moved by (dy, dx)."""
        h, w = a.shape[:2]
        ya, yb = (0, dy) if dy >= 0 else (-dy, 0)
        xa, xb = (0, dx) if dx >= 0 else (-dx, 0)
        hh, ww = h - abs(dy), w - abs(dx)
        if hh < h // 2 or ww < w // 2:
            return None, None
        return a[ya:ya + hh, xa:xa + ww].reshape(-1, 3), b[yb:yb + hh, xb:xb + ww].reshape(-1, 3)

    def _step(self, before, after):
        h0 = torch.stack([h for _, h in before]).mean(0)
        h1 = torch.stack([h for _, h in after]).mean(0)
        content = float(0.5 * (h1 - h0).abs().sum(dim=1).mean())
        if content > _MAX_COLOUR_CHANGE:
            return None, content
        xs, ys = [], []
        for n in range(min(len(before), len(after))):        # pair frames nearest the seam first
            a, b = before[-(n + 1)][0], after[n][0]
            dy, dx = self._shift(a, b)
            pa, pb = self._overlap(a, b, dy, dx)
            if pa is not None:
                xs.append(pa); ys.append(pb)
        if not xs:
            return None, content
        x = torch.cat(xs).to(torch.float64)
        y = torch.cat(ys).to(torch.float64)
        keep = torch.ones(x.shape[0], dtype=torch.bool)
        for _ in range(_ROBUST_ROUNDS + 1):
            xk, yk = x[keep], y[keep]
            mu0, mu1 = xk.mean(0), yk.mean(0)
            sd0, sd1 = xk.std(0, unbiased=False).clamp(min=1e-3), yk.std(0, unbiased=False).clamp(min=1e-3)
            k = (sd1 / sd0).clamp(*_K_LIMITS)
            c = (mu1 - k * mu0).clamp(-_C_LIMIT, _C_LIMIT)
            resid = (y - (x * k + c)).norm(dim=1)             # how badly each pixel fits
            keep = resid <= torch.quantile(resid, 1.0 - _ROBUST_DROP)
        return (k, c), content

    # -- correction
    def _apply(self, frame, k, c):
        if bool((k == 1).all()) and not bool(c.any()):
            return frame
        lab = rgb_to_lab(frame[..., :3].to(self.device, torch.float32), torch.float32)
        kk, cc = k.to(lab.device, lab.dtype), c.to(lab.device, lab.dtype)
        delta = ((lab - cc) / kk - lab) * self.strength
        out = lab_to_rgb(lab + delta, torch.float32).to(frame.device, frame.dtype)
        if frame.shape[-1] > 3:
            out = torch.cat((out, frame[..., 3:]), dim=-1)
        return out

    def stream(self, frames):
        it = iter(frames)
        index = 0
        before = deque(maxlen=self.window)
        for j, join in enumerate(self.joins):
            before_end = join                                # crossfade frames still show the previous clip
            # frames up to the join: corrected with the drift so far; remember the "before" window
            while index < join:
                try:
                    f = next(it)
                except StopIteration:
                    self._finish()
                    return
                if before_end - self.window <= index < before_end:
                    before.append(self._stats(f))
                yield self._apply(f, self.k, self.c)
                index += 1
            # hold back the start of the new clip until the "after" window is measured
            held, after = [], []
            while len(held) < self.settle + self.window:
                try:
                    f = next(it)
                except StopIteration:
                    break
                held.append(f)
                if len(held) > self.settle:
                    after.append(self._stats(f))
                index += 1
            old_k, old_c = self.k.clone(), self.c.clone()
            t = join / self.fps
            if len(before) >= 2 and len(after) >= 2:
                step, content = self._step(list(before), after)
                if step is None:
                    self.log.append("join %d at %.1fs: skipped (colours changed by %.3f: probably a cut)"
                                    % (j + 1, t, content))
                else:
                    sk, sc = step
                    self.k, self.c = sk * self.k, sk * self.c + sc
                    self.log.append("join %d at %.1fs: step saturation %+.1f%%, lightness x%.3f, cast a %+.2f "
                                    "b %+.2f" % (j + 1, t, float((sk[1] + sk[2]) / 2 - 1) * 100, float(sk[0]),
                                                 float(sc[1]), float(sc[2])))
            else:
                self.log.append("join %d at %.1fs: skipped (too few frames to measure)" % (j + 1, t))
            for n, f in enumerate(held):                    # ease into the new correction over `settle` frames
                w = min(1.0, (n + 1) / self.settle)
                yield self._apply(f, old_k + w * (self.k - old_k), old_c + w * (self.c - old_c))
            before.clear()
        for f in it:                                         # the rest of the last clip
            yield self._apply(f, self.k, self.c)
        self._finish()

    def _finish(self):
        _LOG.info(self.summary())

    def summary(self):
        sat = float((self.k[1] + self.k[2]) / 2 - 1) * 100
        head = ("h3_stream_colour: corrected a total drift of saturation %+.1f%%, lightness x%.3f, cast a %+.2f "
                "b %+.2f (strength %.2f) over %d join(s)" % (sat, float(self.k[0]), float(self.c[1]),
                                                             float(self.c[2]), self.strength, len(self.joins)))
        return "\n".join([head] + ["  " + line for line in self.log])
