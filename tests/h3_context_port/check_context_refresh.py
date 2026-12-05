# Regression coverage ported from LatentAnchor.
"""Run from the node folder:  python tests/test_context_refresh.py"""
import importlib, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(ROOT, "tests", "h3_context_port"))
import _comfy_stubs  # noqa: E402,F401
import torch


class NestedTensor:                      # minimal stand-in for comfy.nested_tensor.NestedTensor
    is_nested = True
    def __init__(self, tensors):
        self.tensors = list(tensors)
    def unbind(self):
        return self.tensors

if "comfy.nested_tensor" not in sys.modules:
    comfy = types.ModuleType("comfy"); nt = types.ModuleType("comfy.nested_tensor")
    nt.NestedTensor = NestedTensor; comfy.nested_tensor = nt
    sys.modules["comfy"] = comfy; sys.modules["comfy.nested_tensor"] = nt

import importlib.util, pathlib
_spec = importlib.util.spec_from_file_location("_smarttools_h3_port", pathlib.Path(ROOT) / "h3_context" / "__init__.py", submodule_search_locations=[str(pathlib.Path(ROOT) / "h3_context")])
pkg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pkg
_spec.loader.exec_module(pkg)
torch.set_num_threads(1)
cr = importlib.import_module(pkg.__name__ + ".h3_context_refresh")
ext, ins = cr.SmartH3ExtractContextTail(), cr.SmartH3InsertContextTail()

torch.manual_seed(0)
T = 37                                    # 124 frames
video = torch.randn(1, 24, T, 48, 48)
audio = torch.randn(1, 128, 1, 207)       # ~124 frames of audio at 40 Hz
src = {"samples": [video, audio]}         # pack's Load Latent format


def fake_refine(latent, change=0.3):
    """What the sampler does with these masks: mask-1 tokens change, mask-0 tokens come back exact."""
    v, a = latent["samples"].unbind()
    vm, am = latent["noise_mask"].unbind()
    v2 = v + change * torch.randn_like(v) * vm
    a2 = a + change * torch.randn_like(a) * am
    return {"samples": NestedTensor((v2, a2))}


def test_extract_shapes_masks_and_sizes():
    out, w, h, length, overlap, info = ext.extract(src)
    v, a = out["samples"].unbind()
    vm, am = out["noise_mask"].unbind()
    assert v.shape == (1, 24, 12, 48, 48) and torch.equal(v, video[:, :, 25:])
    assert a.shape == (1, 128, 1, 65) and torch.equal(a, audio[..., -65:])
    assert vm.shape == (1, 1, 12, 48, 48) and am.shape == (1, 1, 1, 65) and torch.all(am == 0)
    per_tok = vm[0, 0, :, 0, 0]
    assert torch.all(per_tok[:7] == 1) and torch.all(per_tok[10:] == 0)            # full ... exact seam
    assert torch.allclose(per_tok[7:10], torch.tensor([0.8536, 0.5, 0.1464]), atol=1e-3)
    assert torch.all(vm == per_tok.view(1, 1, -1, 1, 1))                           # same value per token
    assert (w, h, length, overlap) == (768, 768, 39, 5)
    assert "39 frames (768x768)" in info and "video_overlap_frames to 5" in info

def test_overlap_frames_follow_token_layout():
    assert [cr.exact_seam_frames(12, k) for k in (0, 1, 2, 3, 7)] == [0, 4, 5, 9, 22]
    full = cr.refresh_mask_values(12, 0, 0)
    assert torch.all(full == 1)                                                    # old behaviour available
    out, *_, overlap, _ = ext.extract(src, keep_exact_tokens=0, ramp_tokens=0)
    assert overlap == 0 and torch.all(out["noise_mask"].unbind()[0] == 1)

def test_no_change_roundtrip_is_exact():
    tail, *_ = ext.extract(src)
    out, report = ins.insert(src, {"samples": tail["samples"]})
    assert torch.equal(out["samples"][0], video) and out["samples"][1] is audio
    assert "no change" in report and "noise_mask" not in out

def test_refined_tail_replaces_only_the_tail():
    tail, *_ = ext.extract(src)
    refined = fake_refine(tail)
    out, report = ins.insert(src, refined)
    new = out["samples"][0]
    assert torch.equal(new[:, :, :25], video[:, :, :25])
    assert torch.equal(new[:, :, 25:], refined["samples"].unbind()[0])
    assert torch.equal(out["samples"][1], audio)                    # original audio kept
    assert "max diff 0.00e+00" in report                            # protected audio came back exact
    rms = float(report.split("change from original: ")[1].split()[0])
    assert 0.1 < rms < 0.4 and "per token (oldest -> seam)" in report
    assert torch.equal(new[:, :, -2:], video[:, :, -2:])                          # seam tokens exact
    assert "last 2 token(s) unchanged (5 frames identical" in report

def test_nested_source_and_output_formats():
    nested_src = {"samples": NestedTensor((video, audio))}
    tail, *_ = ext.extract(nested_src)
    out, _ = ins.insert(nested_src, fake_refine(tail))
    assert getattr(out["samples"], "is_nested", False)
    out, _ = ins.insert(nested_src, fake_refine(tail), output_format="list")
    assert isinstance(out["samples"], list)

def test_mismatch_errors():
    tail, *_ = ext.extract(src, context_length=22)                  # 7 tokens
    try:
        ins.insert(src, fake_refine(tail), context_length=39); assert False
    except ValueError as e:
        assert "same context_length" in str(e)
    short = {"samples": [video, audio[..., :30]]}
    try:
        ext.extract(short); assert False
    except ValueError as e:
        assert "needs 65" in str(e)



def test_latent_to_av_preserves_streams_and_metadata_without_mutating_input():
    converter = pkg.NODE_CLASS_MAPPINGS["SmartH3LatentToAV"]()
    for samples in ([video, audio], (video, audio), NestedTensor((video, audio))):
        mask = object()
        source = {"samples": samples, "noise_mask": mask, "batch_index": [0]}
        (out,) = converter.convert(source)
        assert out is not source and getattr(out["samples"], "is_nested", False)
        v, a = out["samples"].unbind()
        assert v is video and a is audio
        assert out["samples"].unbind()[-1] is audio  # VAE Decode Audio's stream access
        assert "noise_mask" not in out and source["noise_mask"] is mask
        assert source["samples"] is samples and out["batch_index"] == [0]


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
