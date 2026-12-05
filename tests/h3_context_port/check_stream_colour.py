# Regression coverage ported from LatentAnchor.
"""Run from the node folder:  python tests/test_stream_colour.py"""
import importlib, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(ROOT, "tests", "h3_context_port"))
import _comfy_stubs  # noqa: E402,F401
import torch

import importlib.util, pathlib
_spec = importlib.util.spec_from_file_location("_smarttools_h3_port", pathlib.Path(ROOT) / "h3_context" / "__init__.py", submodule_search_locations=[str(pathlib.Path(ROOT) / "h3_context")])
pkg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pkg
_spec.loader.exec_module(pkg)
torch.set_num_threads(1)
sc = importlib.import_module(pkg.__name__ + ".h3_stream_colour")
common = importlib.import_module(pkg.__name__ + ".h3_tail_common")
CPU = torch.device("cpu")

CLIP, CTX, OV = 124, 39, 5          # clip frames, context frames, crossfade frames (your settings)
NEW = CLIP - CTX                    # new frames per extension
HOP = (torch.tensor([0.99, 0.97, 0.97], dtype=torch.float64),   # per hop: seen = k * prev + c
       torch.tensor([0.3, 0.0, 0.3], dtype=torch.float64))      # (like the test card: desaturate, dim, yellow)


def scene(h=96, w=128, seed=0, tint=(0.55, 0.45, 0.42)):
    g = torch.Generator().manual_seed(seed)
    fy = torch.fft.fftfreq(h).view(-1, 1); fx = torch.fft.rfftfreq(w).view(1, -1)
    r = (fx * fx + fy * fy).sqrt().clamp(min=1 / h)
    ch = [torch.fft.irfft2(torch.randn(h, w // 2 + 1, dtype=torch.complex64, generator=g) / r, s=(h, w))
          for _ in range(3)]
    x = torch.stack(ch, -1)
    return ((x - x.mean()) / x.std() * 0.15 + torch.tensor(tint)).clamp(0, 1)


def drifted(img, hops):
    k, c = torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    for _ in range(hops):
        k, c = HOP[0] * k, HOP[0] * c + HOP[1]
    lab = common.rgb_to_lab(img, torch.float64)
    return common.lab_to_rgb(lab * k + c, torch.float32)


def chain(n_ext=6, content=None, cut_at=None):
    """Output stream like the stream node's: clip 1, then each extension's new frames; the OV frames before
    a join blend two copies of the same frames, so they keep the previous clip's drift."""
    content = content or (lambda i: BASE)
    frames, joins = [], []
    for i in range(CLIP):
        frames.append(content(i))
    for e in range(1, n_ext + 1):
        joins.append(len(frames))
        for n in range(NEW):
            i = len(frames)
            img = OTHER if cut_at is not None and e >= cut_at else content(i)   # a cut stays on the new scene
            frames.append(drifted(img, e))
    frames[:CLIP] = [drifted(f, 0) for f in frames[:CLIP]]
    return frames, joins


def lab_mean(f):
    return common.rgb_to_lab(f, torch.float64).reshape(-1, 3).mean(0)


def err(a, b):
    return float((lab_mean(a) - lab_mean(b)).norm())


BASE = scene()
OTHER = scene(seed=7, tint=(0.35, 0.45, 0.60))


def correct(frames, joins, **kw):
    corr = sc.SeamColourCorrector(joins, overlaps=[OV] * len(joins), device=CPU, **kw)
    return list(corr.stream(frames)), corr


def test_join_positions():
    assert sc.join_positions([CLIP, CLIP, CLIP], [0, CTX, CTX]) == [CLIP, CLIP + NEW]

def test_drift_removed_on_static_scene():
    frames, joins = chain()
    out, corr = correct(frames, joins)
    raw, fixed = err(frames[-1], BASE), err(out[-1], BASE)
    assert raw > 1.5 and fixed < 0.15 * raw, (raw, fixed)
    assert "saturation -16" in corr.summary() or "saturation -17" in corr.summary(), corr.summary()

def test_first_clip_untouched_and_correction_constant_within_clips():
    frames, joins = chain(3)
    out, _ = correct(frames, joins)
    for i in range(CLIP):
        assert torch.equal(out[i], frames[i])
    settle = 2
    offs = [lab_mean(out[i]) - lab_mean(frames[i]) for i in range(joins[1] + settle, joins[2])]
    assert max(float((o - offs[0]).norm()) for o in offs) < 1e-3

def test_corrected_output_is_continuous_across_joins():
    frames, joins = chain(4)
    out, _ = correct(frames, joins)
    for j in joins:
        raw_jump = err(frames[j], frames[j - 1])
        fixed_jump = err(out[j + 2], out[j - 1])              # after the short settle
        assert raw_jump > 0.2 and fixed_jump < 0.2 * raw_jump, (j, raw_jump, fixed_jump)

def test_cut_at_a_join_is_skipped():
    frames, joins = chain(4, cut_at=2)
    out, corr = correct(frames, joins)
    assert "join 2" in corr.summary() and "skipped (colours changed" in corr.summary(), corr.summary()
    assert sum("step saturation" in l for l in corr.log) == 3

def test_strength_scales_the_correction():
    frames, joins = chain()
    full, _ = correct(frames, joins)
    half, _ = correct(frames, joins, strength=0.5)
    raw, f, h = err(frames[-1], BASE), err(full[-1], BASE), err(half[-1], BASE)
    assert f < h < raw and abs(h - raw / 2) < 0.25 * raw, (raw, h, f)

def test_slow_pan_still_measures_drift():
    # 0.3 px/frame on a 128 px frame = the same share of the frame as ~2.3 px/frame at 992 px wide
    wide = scene(96, 128 * 6, seed=3)
    content = lambda i: wide[:, int(i * 0.3):int(i * 0.3) + 128]
    frames, joins = chain(5, content=content)
    out, corr = correct(frames, joins)
    clean_end = content(len(frames) - 1)
    raw, fixed = err(frames[-1], clean_end), err(out[-1], clean_end)
    assert fixed < 0.35 * raw, (raw, fixed, corr.summary())

def test_short_stream_does_not_crash():
    frames, joins = chain(2)
    out, corr = correct(frames[: joins[1] + 3], joins)                # ends right after a join
    assert len(out) == joins[1] + 3 and "too few frames" in corr.summary()

def test_stream_node_has_two_simple_settings():
    stream = importlib.import_module(pkg.__name__ + ".h3_mc_streaming")
    opt = list(stream.SmartH3StreamAVExtensionsToVHS.INPUT_TYPES()["optional"])
    assert opt[opt.index("start_mode"):] == ["start_mode", "colour_anchor", "colour_strength"]
    spec = stream.SmartH3StreamAVExtensionsToVHS.INPUT_TYPES()["optional"]
    assert spec["colour_anchor"][1]["default"] is False and spec["colour_strength"][1]["default"] == 1.0


def test_person_moving_in_a_still_shot():
    """A small figure walking across a static room doesn't disturb the measurement much."""
    fig = scene(30, 20, seed=11, tint=(0.70, 0.30, 0.30))
    def content(i):
        img = BASE.clone()
        x = int(10 + (i * 0.6) % 90)
        img[40:70, x:x + 20] = fig
        return img
    frames, joins = chain(5, content=content)
    out, corr = correct(frames, joins)
    clean_end = content(len(frames) - 1)
    raw, fixed = err(frames[-1], clean_end), err(out[-1], clean_end)
    assert fixed < 0.35 * raw, (raw, fixed, corr.summary())

def test_fast_pan_is_still_aligned():
    wide = scene(96, 128 * 12, seed=3)
    content = lambda i: wide[:, int(i * 1.5):int(i * 1.5) + 128]   # ~12 px/frame at 992 px wide
    frames, joins = chain(5, content=content)
    out, corr = correct(frames, joins)
    clean_end = content(len(frames) - 1)
    raw, fixed = err(frames[-1], clean_end), err(out[-1], clean_end)
    assert fixed < 0.35 * raw, (raw, fixed, corr.summary())


if __name__ == "__main__":
    import traceback
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print("PASS", name)
        except Exception:
            failed += 1; print("FAIL", name); traceback.print_exc()
    print("\n%d passed, %d failed" % (len(tests) - failed, failed))

    sys.exit(1 if failed else 0)
