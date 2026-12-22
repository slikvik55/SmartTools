# Regression coverage ported from LatentAnchor.
"""Tests for the nodes ported from ComfyUI-H3-Motion-Context-MultiRef.
Run from the node folder:  python tests/test_motion_context_port.py
Stand-ins for the few ComfyUI modules these nodes use are installed when ComfyUI isn't importable."""
import importlib, os, re, shutil, sys, tempfile, types
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(ROOT, "tests", "h3_context_port"))
import _comfy_stubs  # noqa: E402,F401
from unittest import mock
import torch

OUT = _comfy_stubs.OUT

import importlib.util, pathlib
_spec = importlib.util.spec_from_file_location("_smarttools_h3_port", pathlib.Path(ROOT) / "h3_context" / "__init__.py", submodule_search_locations=[str(pathlib.Path(ROOT) / "h3_context")])
pkg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pkg
_spec.loader.exec_module(pkg)
torch.set_num_threads(1)
io = importlib.import_module(pkg.__name__ + ".h3_mc_latent_io")
core = importlib.import_module(pkg.__name__ + ".h3_mc_core")
stream = importlib.import_module(pkg.__name__ + ".h3_mc_streaming")
NT = sys.modules["comfy.nested_tensor"].NestedTensor
g = torch.Generator().manual_seed(0)


def clip(T=37, A=207):
    return {"samples": [torch.randn(1, 24, T, 6, 8, generator=g), torch.randn(1, 64, 1, A, generator=g)]}


def test_registered_with_distinct_ids():
    assert "SmartH3ContinuationAnchor" in pkg.NODE_CLASS_MAPPINGS
    assert set(pkg.NODE_CLASS_MAPPINGS) == set(pkg.NODE_DISPLAY_NAME_MAPPINGS)
    for key, cls in pkg.NODE_CLASS_MAPPINGS.items():
        assert key.startswith("SmartH3") and cls.__name__ == key
        assert pkg.NODE_DISPLAY_NAME_MAPPINGS[key].startswith("Smart ")
        assert cls.CATEGORY == "slikvik/H3"
    assert stream.SmartH3StreamAVExtensionsToVHS.OUTPUT_NODE is True


def test_project_continuation_reads_only_required_saved_slots():
    from unittest import mock
    node = pkg.NODE_CLASS_MAPPINGS["SmartH3ProjectContinuation"]()
    save = io.SmartH3MotionContextSaveLatent().save
    model, target = object(), clip()
    name = "Project with spaces"
    base = dict(model=model, latent=target, project_name=name)
    first = node.prepare(**base, clip_number=1)
    assert first[0] is model and first[1] is target
    assert first[2:] == (0, "SmartProjects/Project with spaces/clip", 1)
    assert node.IS_CHANGED(name, 1, "full", 0.7) == ()
    root, previous = clip(), clip()
    (root_path,) = save(root, *first[3:])

    def check_anchor(model_arg, root_arg, masked, strength, mode):
        assert model_arg is model and torch.equal(root_arg["samples"][0], root["samples"][0])
        assert strength == 0.7 and mode == "full"
        return "patched", masked

    loader = io.SmartH3MotionContextLoadLatent
    with mock.patch.object(pkg.SmartH3ContinuationAnchor, "patch", side_effect=check_anchor), \
         mock.patch.object(loader, "load", autospec=True, side_effect=loader.load) as reads:
        second = node.prepare(**base, clip_number=2)
        assert reads.call_count == 1 and second[0] == "patched" and second[2] == 39
        assert torch.equal(second[1]["samples"].unbind()[0][:, :, :12], root["samples"][0][:, :, -12:])
        save(previous, *second[3:])
        third = node.prepare(**base, clip_number=3)
        assert reads.call_count == 3 and third[3:] == (first[3], 3)
        assert torch.equal(third[1]["samples"].unbind()[0][:, :, :12], previous["samples"][0][:, :, -12:])

    old_stamp = node.IS_CHANGED(name, 3, "full", 0.7)
    save(clip(), first[3], 1)
    assert old_stamp != node.IS_CHANGED(name, 3, "full", 0.7)
    os.remove(root_path)
    # Clip 4 can use clip 2's appearance and clip 3's motion without clip 1.
    context = clip()
    save(context, first[3], 3)
    with mock.patch.object(pkg.SmartH3ContinuationAnchor, "patch",
                           side_effect=lambda model, ref, masked, *args: (model, masked)) as patch:
        fourth = node.prepare(**base, clip_number=4, anchor_clip=2)
        assert torch.equal(patch.call_args.args[1]["samples"][0], previous["samples"][0])
        assert torch.equal(fourth[1]["samples"].unbind()[0][:, :, :12], context["samples"][0][:, :, -12:])
    stamp = node.IS_CHANGED(name, 4, "full", 0.7, anchor_clip=2)
    save(clip(), first[3], 2)
    assert stamp != node.IS_CHANGED(name, 4, "full", 0.7, anchor_clip=2)
    try:
        node.prepare(**base, clip_number=4, anchor_clip=4)
    except ValueError as error:
        assert "between 1 and 3" in str(error)
    else:
        raise AssertionError("The current output slot cannot anchor its own reroll")
    for mode, strength in (("disabled", 0.7), ("full", 0)):
        plain = node.prepare(**base, clip_number=3, anchor_mode=mode, strength=strength)
        assert plain[0] is model and "noise_mask" in plain[1] and plain[2] == 39
        assert len(node.IS_CHANGED(name, 3, mode, strength)) == 1
    try:
        node.prepare(**base, clip_number=3)
    except FileNotFoundError as error:
        assert name in str(error) and "saved clip 1" in str(error)
    else:
        raise AssertionError("Missing anchor should identify the required project slot")


def test_pack_registration_preserves_existing_nodes_and_original_ids():
    import ast
    import pathlib
    root = pathlib.Path(ROOT)
    package_name = "_smarttools_h3_integration"
    # Isolate unrelated SmartTools dependencies while executing the actual pack entry point.
    tree = ast.parse((root / "__init__.py").read_text(encoding="utf-8"))
    existing = {}
    for statement in tree.body:
        if not isinstance(statement, ast.ImportFrom) or statement.level != 1 or statement.module == "h3_context":
            continue
        module = types.ModuleType(package_name + "." + statement.module)
        sentinel = type(statement.module, (), {})
        existing[statement.module] = sentinel
        module.NODE_CLASS_MAPPINGS = {statement.module: sentinel}
        module.NODE_DISPLAY_NAME_MAPPINGS = {statement.module: statement.module}
        sys.modules[module.__name__] = module
    spec = importlib.util.spec_from_file_location(package_name, root / "__init__.py", submodule_search_locations=[str(root)])
    full_pack = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = full_pack
    routes = types.SimpleNamespace(get=lambda path: lambda fn: fn)
    server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes)))
    with mock.patch.dict(sys.modules, {"server": server}):
        spec.loader.exec_module(full_pack)
    assert len(full_pack.NODE_CLASS_MAPPINGS) == len(existing) + len(pkg.NODE_CLASS_MAPPINGS)
    assert all(full_pack.NODE_CLASS_MAPPINGS[key] is cls for key, cls in existing.items())
    assert set(pkg.NODE_CLASS_MAPPINGS) <= set(full_pack.NODE_CLASS_MAPPINGS)
    originals = {key.replace("SmartH3", "MiniMaxH3"): object() for key in pkg.NODE_CLASS_MAPPINGS}
    originals["MiniMaxH3StreamLiveExtensionAVToVHS"] = originals.pop("MiniMaxH3StreamAVExtensionsToVHS")
    merged = {**originals, **full_pack.NODE_CLASS_MAPPINGS}
    assert len(merged) == len(originals) + len(full_pack.NODE_CLASS_MAPPINGS)
    assert all(merged[key] is cls for key, cls in originals.items())


def test_save_load_roundtrip_and_names():
    c = clip(); v, a = c["samples"]
    nested = {"samples": NT((v, a))}
    path = io.SmartH3MotionContextSaveLatent().save(nested, "h3_test/clip", 2)
    path = path["result"][0] if isinstance(path, dict) else path[0]
    assert os.path.basename(path) == "clip_00002.safetensors"
    back = io.SmartH3MotionContextLoadLatent().load("h3_test", 2)[0]["samples"]
    assert isinstance(back, list) and torch.equal(back[0], v) and torch.equal(back[1], a)
    auto = io.SmartH3MotionContextSaveLatent().save(nested, "h3_test/clip", 0)
    auto = auto["result"][0] if isinstance(auto, dict) else auto[0]
    assert auto.endswith("_.safetensors")                       # auto-numbered saves keep their underscore
    try:
        io.SmartH3MotionContextLoadLatent().load("h3_test", 7); assert False
    except Exception:
        pass


def test_prompt_text_follows_the_latent_filename_and_reroll():
    from pathlib import Path
    save = io.SmartH3MotionContextSaveLatent().save
    prefix = "h3_prompts/clip"
    text = "  Café coat\r\n[Shot 2]\n"
    fixed, = save(clip(), prefix, 2, text)
    sidecar = Path(fixed).with_suffix(".txt")
    assert sidecar.read_bytes() == text.encode("utf-8")
    save(clip(), prefix, 2, "Replacement")
    before = Path(fixed).read_bytes()
    replace = os.replace
    def locked_slot(source, target):
        if target == fixed:
            raise PermissionError("locked")
        replace(source, target)
    with mock.patch.object(io.os, "replace", side_effect=locked_slot):
        try:
            save(clip(), prefix, 2, "Rejected")
        except RuntimeError as error:
            assert "locked" in str(error)
        else:
            raise AssertionError("Expected locked clip to fail")
    assert sidecar.read_text() == "Replacement" and Path(fixed).read_bytes() == before
    auto, = save(clip(), prefix, 0, "")
    assert Path(auto).with_suffix(".txt").read_bytes() == b""
    plain, = save(clip(), prefix, 3)
    assert not Path(plain).with_suffix(".txt").exists()


def test_selected_latent_mode():
    from unittest import mock
    c = clip()
    (path,) = io.SmartH3MotionContextSaveLatent().save(c, "selected/clip", 1)
    loader = io.SmartH3MotionContextLoadLatent()
    with mock.patch.object(io.folder_paths, "get_input_directory", return_value=OUT, create=True):
        selected = os.path.relpath(path, OUT)
        loaded = loader.load("missing", 99, False, selected)[0]["samples"]
        assert all(torch.equal(a, b) for a, b in zip(loaded, c["samples"]))
        assert loader.IS_CHANGED("missing", 99, False, selected) != float("inf")
        try:
            loader.load("missing", 0, False, "")
        except ValueError:
            pass
        else:
            raise AssertionError("Missing selection should fail")


def test_save_failure_preserves_previous_slot_and_cleans_temporary_file():
    from unittest import mock
    saver = io.SmartH3MotionContextSaveLatent()
    (path,) = saver.save(clip(), "h3_failure/clip", 2)
    with open(path, "rb") as source:
        before = source.read()
    def partial_write(tensors, filename, **kwargs):
        assert filename != path and not filename.endswith(".safetensors")
        with open(filename, "wb") as destination:
            destination.write(b"unfinished")
        raise OSError("Access is denied")
    for patched, failure in (("_st_save", partial_write), ("os.replace", PermissionError("locked"))):
        options = {"side_effect": failure}
        with mock.patch.object(io, "_st_save", **options) if patched == "_st_save" else mock.patch.object(io.os, "replace", **options):
            try:
                saver.save(clip(), "h3_failure/clip", 2)
            except RuntimeError as error:
                assert path in str(error) and "left unchanged" in str(error)
            else:
                raise AssertionError("Expected save failure")
        with open(path, "rb") as source:
            assert source.read() == before
        assert os.listdir(os.path.dirname(path)) == ["clip_00002.safetensors"]


def test_overwrite_keeps_cached_loaded_latent_unchanged():
    saver = io.SmartH3MotionContextSaveLatent()
    first = clip()
    saver.save(first, "h3_reroll/clip", 2)
    (loaded,) = io.SmartH3MotionContextLoadLatent().load("h3_reroll", 2)
    second = clip(T=12, A=65)
    saver.save(second, "h3_reroll/clip", 2)
    (new,) = io.SmartH3MotionContextLoadLatent().load("h3_reroll", 2)
    assert all(torch.equal(a, b) for a, b in zip(first["samples"], loaded["samples"]))
    assert all(torch.equal(a, b) for a, b in zip(second["samples"], new["samples"]))


def test_windows_locked_slot_is_preserved_and_can_be_saved_after_release():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    windows = ctypes.WinDLL("kernel32", use_last_error=True)
    windows.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                   ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    windows.CreateFileW.restype = wintypes.HANDLE
    windows.CloseHandle.argtypes = [wintypes.HANDLE]
    windows.CloseHandle.restype = wintypes.BOOL
    saver = io.SmartH3MotionContextSaveLatent()
    (path,) = saver.save(clip(), "h3_windows_lock/clip", 2)
    # Deny writes and replacement while a reader has the clip open.
    handle = windows.CreateFileW(path, 0x80000000, 1, None, 3, 0x80, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    replacement = clip(T=12, A=65)
    try:
        try:
            io._st_save(dict(zip(("video", "audio"), replacement["samples"])), path)
        except Exception:
            pass
        else:
            raise AssertionError("Windows reader should block the original direct-write implementation")
        with open(path, "rb") as source:
            before = source.read()
        try:
            saver.save(replacement, "h3_windows_lock/clip", 2)
        except RuntimeError as error:
            assert path in str(error) and "locked" in str(error)
        else:
            raise AssertionError("A locked clip slot must report the destination path")
        with open(path, "rb") as source:
            assert source.read() == before
        assert os.listdir(os.path.dirname(path)) == ["clip_00002.safetensors"]
    finally:
        windows.CloseHandle(handle)
    saver.save(replacement, "h3_windows_lock/clip", 2)
    (loaded,) = io.SmartH3MotionContextLoadLatent().load("h3_windows_lock", 2)
    assert all(torch.equal(a, b) for a, b in zip(replacement["samples"], loaded["samples"]))

def test_context_copies_tail_and_masks_it():
    src = clip()
    tgt = {"samples": NT((torch.zeros(1, 24, 37, 6, 8), torch.zeros(1, 64, 1, 207)))}
    out, trim = core.SmartH3GeneratedAVMaskedContext().prepare(tgt, src, 39, 0)
    v, a = out["samples"].unbind(); vm, am = out["noise_mask"].unbind()
    assert trim == 39
    assert torch.equal(v[:, :, :12], src["samples"][0][:, :, -12:]) and torch.all(v[:, :, 12:] == 0)
    assert torch.equal(a[..., :65], src["samples"][1][..., -65:]) and torch.all(a[..., 65:] == 0)
    assert torch.all(vm[:, :, :12] == 0) and torch.all(vm[:, :, 12:] == 1)
    assert torch.all(am[..., :65] == 0) and torch.all(am[..., 65:] == 1)

def test_context_audio_feather_and_rejects_short_context():
    src = clip()
    tgt = {"samples": NT((torch.zeros(1, 24, 37, 6, 8), torch.zeros(1, 64, 1, 207)))}
    out, _ = core.SmartH3GeneratedAVMaskedContext().prepare(tgt, src, 39, 8)
    am = out["noise_mask"].unbind()[1][0, 0, 0]
    assert torch.all(am[:57] == 0) and torch.all(am[57:64] > 0) and float(am[64]) == 1.0
    for ctx in (5, 22):                                         # need 39+ frames for an exact AV boundary
        try:
            core.SmartH3GeneratedAVMaskedContext().prepare(tgt, src, ctx, 8); assert False
        except ValueError:
            pass

def test_native_mask_support_is_required():
    model = sys.modules["comfy.ldm.minimax.model"]
    if not hasattr(model.MiniMaxH3Model.forward, "__code__") or "STUB" in os.environ.get("H3_TEST", "STUB"):
        saved = model.MiniMaxH3Model.forward
        model.MiniMaxH3Model.forward = lambda self, x, timestep, context, **kw: None
        try:
            core._require_h3_mask_support(); assert False
        except RuntimeError as e:
            assert "PR #15375" in str(e)
        finally:
            model.MiniMaxH3Model.forward = saved
    assert core._require_h3_mask_support() is True


def _spans(T):
    return [(c * 17 + (0 if p == 0 else 1 + 4 * (p - 1)), 1 if p == 0 else 4)
            for c, p in (divmod(t, 5) for t in range(T))]

class _VideoVAE:
    def decode(self, z):
        sp = _spans(z.shape[2])
        rgb = torch.sigmoid(z[0, :3]).permute(1, 2, 3, 0)
        f = torch.empty(sp[-1][0] + sp[-1][1], *rgb.shape[1:])
        for t, (s, n) in enumerate(sp):
            f[s:s + n] = rgb[t]
        return f.unsqueeze(0)

class _AudioVAE:
    audio_sample_rate = 48000
    def decode(self, a):
        return torch.tanh(a[0, :2, 0].repeat_interleave(1200, -1).T).unsqueeze(0)

def capture_stream(frames, audio, *args, **kwargs):
    capture_stream.last = {"frames": torch.stack(list(frames)), "audio": audio}
    return {"ui": {"animated": (True,)}, "result": ((True, ["x.mp4"]),)}


@mock.patch.object(stream, "_encode_stream", capture_stream)
def _combine_marked_project(context, video_steps, audio_ticks):
    continuation = pkg.SmartH3ProjectContinuation()
    combine = pkg.SmartH3CombineLatentsToVideo()
    name = f"Sync {context}"
    previous = None
    for index in range(1, 6):
        # 141 frames = 235 audio ticks. Frame 51 and tick 85 coincide.
        target = clip(T=42, A=235)
        video, audio = target["samples"]
        video.fill_(-2)
        video[:, :, 15] = 2
        audio.zero_()
        audio[..., 85] = 1
        # Distinct tails make an off-by-one copy visible.
        video[:, :, -video_steps:] = -2 - index
        audio[..., -audio_ticks:] = -0.01 * index
        options = {} if context == 39 else {"context_length": context}
        _, masked, trim, prefix, slot = continuation.prepare(
            None, target, name, index, anchor_mode="disabled", **options)
        current = core._streams_from_latent(masked)
        if previous is not None:
            assert trim == context
            assert torch.equal(current[0][:, :, :video_steps], previous[0][:, :, -video_steps:])
            assert torch.equal(current[1][..., :audio_ticks], previous[1][..., -audio_ticks:])
            assert torch.equal(current[1][..., audio_ticks:], audio[..., audio_ticks:])
        previous = current
        io.SmartH3MotionContextSaveLatent().save(masked, prefix, slot)

    options = {} if context == 39 else {"context_frames": context}
    combine.combine(_VideoVAE(), _AudioVAE(), name, **options)
    frames = capture_stream.last["frames"]
    wave = capture_stream.last["audio"]["waveform"]
    samples_per_frame = 48000 // 24
    expected_frames = 141 + 4 * (141 - context)
    assert frames.shape[0] == expected_frames and wave.shape == (1, 2, expected_frames * samples_per_frame)
    flashes = torch.where(frames[:, 0, 0, 0] > 0.8)[0].tolist()
    assert flashes == [51 + i * (141 - context) for i in range(5)]
    for channel in wave[0]:
        clicks = torch.where((channel[1:] > 0.5) & (channel[:-1] <= 0.5))[0] + 1
        assert clicks.tolist() == [frame * samples_per_frame for frame in flashes]
    return frames, wave


@mock.patch.object(stream, "_encode_stream", capture_stream)
def test_project_released_overlap_uses_new_video_and_original_audio_clock():
    name = "Released overlap"
    node = pkg.SmartH3ProjectContinuation()
    save = io.SmartH3MotionContextSaveLatent().save
    target = clip(T=42, A=235)
    target["samples"][0].fill_(-2)
    _, first, _, prefix, slot = node.prepare(None, target, name, 1)
    save(first, prefix, slot)
    next_clip = clip(T=42, A=235)
    next_clip["samples"][0].fill_(2)
    _, second, trim, prefix, slot = node.prepare(None, next_clip, name, 2, clip_mode="Disabled", drop_last=17)
    assert trim == 39
    video_mask, audio_mask = second["noise_mask"].unbind()
    assert torch.all(video_mask[:, :, :7] == 0) and torch.all(video_mask[:, :, 7:] == 1)
    video, audio = core._streams_from_latent(second)
    torch.testing.assert_close(video[:, :, :7], target["samples"][0][:, :, -12:-5])
    torch.testing.assert_close(video[:, :, 7:], next_clip["samples"][0][:, :, 7:])
    torch.testing.assert_close(audio[..., :65], target["samples"][1][..., -65:])
    save(second, prefix, slot)
    pkg.SmartH3CombineLatentsToVideo().combine(_VideoVAE(), _AudioVAE(), name)
    frames = capture_stream.last["frames"]
    assert frames.shape[0] == 243
    assert torch.all(frames[:124] < 0.2) and torch.all(frames[124:] > 0.8)
    assert capture_stream.last["audio"]["waveform"].shape[-1] == 243 * 2000


def test_project_keystone_grafts_and_restores_without_geiru():
    node = pkg.SmartH3ProjectContinuation()
    name = "Keystone project"
    class Model:
        def clone(self):
            return Model()

        def add_wrapper_with_key(self, kind, key, wrapper):
            self.restore = wrapper

    model = Model()
    _, first, _, prefix, slot = node.prepare(model, clip(), name, 1, clip_mode="Keystone")
    io.SmartH3MotionContextSaveLatent().save(first, prefix, slot)
    previous = clip()
    io.SmartH3MotionContextSaveLatent().save(previous, prefix, 2)
    attention = mock.Mock(side_effect=lambda model, context, balance: (model,))
    extensions = types.SimpleNamespace(WrappersMP=types.SimpleNamespace(OUTER_SAMPLE=object()))
    with mock.patch.dict(sys.modules, {
        "comfy.patcher_extension": extensions,
        pkg.__name__ + ".h3_keystone_attention": types.SimpleNamespace(patch_keystone_attention=attention),
    }):
        for mode in ("Keystone", "Keystone Attention"):
            patched, prepared, *_ = node.prepare(model, clip(), name, 3, clip_mode=mode, drop_last=17)
            grafted, audio = prepared["samples"].unbind()
            torch.testing.assert_close(grafted[:, :, :1], first["samples"][0][:, :, :1])
            restored, restored_audio = patched.restore(lambda: prepared["samples"]).unbind()
            torch.testing.assert_close(restored[:, :, :7], previous["samples"][0][:, :, -12:-5])
            torch.testing.assert_close(restored[:, :, 7:], grafted[:, :, 7:])
            assert restored_audio is audio
    attention.assert_called_once()
    assert attention.call_args.args[1:] == (
        {"clown_keyframe_slots": [0], "geiru_held_latents": list(range(7))}, 10.0)
    # Later Ultimate Upscale chunks have no frozen prefix mask.
    plain = clip()
    with mock.patch.dict(sys.modules, {
        "comfy.patcher_extension": extensions,
        pkg.__name__ + ".h3_keystone_attention": types.SimpleNamespace(patch_keystone_attention=attention),
    }):
        keystone = importlib.import_module(pkg.__name__ + ".h3_keystone")
        patched, prepared = keystone.apply_keystone(model, plain, first, True, 10)
        restored, _ = patched.restore(lambda: prepared["samples"]).unbind()
        torch.testing.assert_close(restored, plain["samples"][0])
        assert attention.call_args.args[1]["geiru_held_latents"] == []


def test_project_context_audio_sync_across_five_clips():
    for context, video_steps, audio_ticks in ((39, 12, 65), (5, 2, 8), (22, 7, 37)):
        _combine_marked_project(context, video_steps, audio_ticks)


@mock.patch.object(stream, "_encode_stream", capture_stream)
def test_zero_context_combines_three_independent_edits():
    continuation = pkg.SmartH3ProjectContinuation()
    combine = pkg.SmartH3CombineLatentsToVideo()
    name = "Independent reference edits"
    model = object()
    videos, waveforms = {}, {}
    # Render out of order, including clip 3 before clip 1 exists.
    for index in (3, 1, 2):
        target = clip(T=27, A=150)  # 90 video frames, exactly 150 audio ticks
        assert continuation.IS_CHANGED(name, index, "full", 0.7, context_length=0) == ()
        out_model, out_latent, trim, prefix, slot = continuation.prepare(
            model, target, name, index, context_length=0)
        assert out_model is model and out_latent["samples"] is target["samples"] and trim == 0 and slot == index
        assert out_latent["smart_h3_overlap"] == (0, 0)
        saved, = io.SmartH3MotionContextSaveLatent().save(out_latent, prefix, slot)
        video, audio = target["samples"]
        videos[index] = core._decode_h3_video_cpu(_VideoVAE(), video)
        waveforms[index], _ = core._decode_h3_audio_cpu(_AudioVAE(), audio)
    combine.combine(_VideoVAE(), _AudioVAE(), name, context_frames=0, saved_latent_path=saved)
    assert torch.equal(capture_stream.last["frames"], torch.cat([videos[i] for i in (1, 2, 3)]))
    assert torch.equal(capture_stream.last["audio"]["waveform"], torch.cat([waveforms[i] for i in (1, 2, 3)], dim=-1))


@mock.patch.object(stream, "_encode_stream", capture_stream)
def _stream(overlap):
    torch.manual_seed(5)
    starter, exts = clip(), [clip() for _ in range(3)]
    kw = {"extension_%d" % (i + 1): e for i, e in enumerate(exts)}
    out = stream.SmartH3StreamAVExtensionsToVHS().stream_to_vhs(
        _VideoVAE(), _AudioVAE(), start_mode="generated", input_count=6, context_frames=39,
        video_overlap_frames=overlap, starter_latent=starter, **kw)
    return out, dict(capture_stream.last)

def test_stream_timeline_audio_and_sink():
    global g
    g = torch.Generator().manual_seed(9)
    out, rec = _stream(39)
    assert rec["frames"].shape[0] == 124 + 3 * (124 - 39)       # 379 frames
    assert rec["audio"]["sample_rate"] == 48000 and rec["audio"]["waveform"].shape[-1] == 379 * 2000
    assert out["ui"]["animated"] == (True,)
    files = out["result"][0]
    assert files == (True, ["x.mp4"])

@mock.patch.object(stream, "_encode_stream", capture_stream)
def test_project_combines_saved_slots_in_order():
    node = pkg.SmartH3CombineLatentsToVideo()
    name = "Combine project"
    prefix = f"SmartProjects/{name}/clip"
    save = io.SmartH3MotionContextSaveLatent().save
    first, last = clip(), clip()
    save(last, prefix, 10)
    save(clip(), prefix, 0)
    assert node.IS_CHANGED(name, saved_latent_path="") != node.IS_CHANGED(name, saved_latent_path="")
    result = node.combine(_VideoVAE(), _AudioVAE(), name, saved_latent_path="")
    assert result == ("x.mp4",)
    assert capture_stream.last["frames"].shape[0] == 124
    stamp = node.IS_CHANGED(name)
    saved_path, = save(first, prefix, 1)
    assert node.IS_CHANGED(name) != stamp
    node.combine(_VideoVAE(), _AudioVAE(), name, saved_latent_path=saved_path)
    project = capture_stream.last
    stream.SmartH3StreamAVExtensionsToVHS().stream_to_vhs(
        _VideoVAE(), _AudioVAE(), starter_latent=first, extension_1=last)
    assert torch.equal(project["frames"], capture_stream.last["frames"])
    assert torch.equal(project["audio"]["waveform"], capture_stream.last["audio"]["waveform"])


def test_disabled_project_combine_skips_project_and_vaes():
    node = pkg.SmartH3CombineLatentsToVideo()
    assert node.check_lazy_status(None, None, enabled=False) == []
    assert node.check_lazy_status(None, None) == ["video_vae", "audio_vae"]
    assert node.IS_CHANGED("missing", enabled=False) is False
    assert node.combine(None, None, "missing", enabled=False) == ("",)
    socket = node.INPUT_TYPES()["optional"]["saved_latent_path"]
    assert socket[0] == io.SmartH3MotionContextSaveLatent.RETURN_TYPES[0]
    assert socket[1]["forceInput"] and not socket[1].get("lazy")


def test_overlap_only_changes_the_seams():
    global g
    g = torch.Generator().manual_seed(9); _, a = _stream(39)
    g = torch.Generator().manual_seed(9); _, b = _stream(5)
    fa, fb = a["frames"], b["frames"]
    diff = (fa - fb).abs().flatten(1).amax(dim=1) > 0
    changed = torch.nonzero(diff).flatten().tolist()
    seams = [124 + i * 85 for i in range(3)]                     # each join ends at these frames
    assert changed and all(any(s - 39 <= f < s for s in seams) for f in changed)
    assert torch.equal(a["audio"]["waveform"], b["audio"]["waveform"])   # audio placement ignores video overlap


def _widget_names(node_cls):
    """Widget order as the frontend builds it: required then optional, skipping socket-only types."""
    it = node_cls.INPUT_TYPES()
    names = []
    for section in ("required", "optional"):
        for name, spec in it.get(section, {}).items():
            kind, opts = spec[0], (spec[1] if len(spec) > 1 else {})
            if opts.get("forceInput") or opts.get("lazy") and kind in ("IMAGE", "AUDIO", "LATENT", "VHS_FILENAMES"):
                continue
            if isinstance(kind, list) or kind in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                names.append(name)
    return names

def test_start_mode_is_a_dropdown_added_last():
    node = stream.SmartH3StreamAVExtensionsToVHS
    it = node.INPUT_TYPES()
    assert "start_mode" not in it["required"]
    kind, opts = it["optional"]["start_mode"]
    assert kind == ["start with T2V/I2V", "start from existing video"] and opts["default"] == "start with T2V/I2V"
    names = _widget_names(node)
    i = names.index("start_mode")
    # every original widget keeps its position; start_mode and the colour settings come after them
    assert names[:5] == ["input_count", "context_frames", "video_overlap_frames", "source_fps", "crop"]
    assert all(not n.startswith("colour_") for n in names[:i])
    assert names[i + 1:] == ["colour_anchor", "colour_strength"]

def test_start_mode_mapping_including_old_values():
    n = stream._normalize_start_mode
    for v in ("start from existing video", "Start from existing video", "existing_video", "load_video"):
        assert n(v) == "existing_video", v
    for v in ("start with T2V/I2V", "generate_starter", "generated", "", None):
        assert n(v) == "generated", v

def test_lazy_inputs_follow_the_dropdown():
    node = stream.SmartH3StreamAVExtensionsToVHS()
    base = dict(video_vae=None, audio_vae=None, input_count=2, context_frames=39, video_overlap_frames=5,
                source_fps=24.0, crop="disabled", filename_prefix="x", pix_fmt="yuv420p", crf=19,
                save_metadata=False, trim_to_audio=True, save_output=True)
    t2v = node.check_lazy_status(**base, start_mode="start with T2V/I2V", starter_latent=None)
    assert t2v == ["starter_latent"]
    for mode in ("start from existing video", "load_video"):
        ex = node.check_lazy_status(**base, start_mode=mode, source_frames=None, source_audio=None)
        assert ex == ["source_frames", "source_audio"], (mode, ex)
    assert node.check_lazy_status(**base, starter_latent=None) == ["starter_latent"]     # default when absent

@mock.patch.object(stream, "_encode_stream", capture_stream)
def test_stream_runs_with_dropdown_value():
    global g
    g = torch.Generator().manual_seed(9)
    starter, exts = clip(), [clip() for _ in range(2)]
    out = stream.SmartH3StreamAVExtensionsToVHS().stream_to_vhs(
        _VideoVAE(), _AudioVAE(), start_mode="start with T2V/I2V", input_count=6, context_frames=39,
        video_overlap_frames=5, starter_latent=starter, extension_1=exts[0], extension_2=exts[1])
    assert capture_stream.last["frames"].shape[0] == 124 + 2 * 85


@mock.patch.object(stream, "_encode_stream", capture_stream)
def test_colour_correction_in_stream_keeps_timeline_and_first_clip():
    global g
    res = {}
    for on in (False, True):
        g = torch.Generator().manual_seed(9)
        starter, exts = clip(), [clip() for _ in range(2)]
        stream.SmartH3StreamAVExtensionsToVHS().stream_to_vhs(
            _VideoVAE(), _AudioVAE(), start_mode="start with T2V/I2V", input_count=6, context_frames=39,
            video_overlap_frames=5, starter_latent=starter, extension_1=exts[0], extension_2=exts[1],
            colour_anchor=on, colour_strength=1.0)
        res[on] = capture_stream.last
    off, on = res[False]["frames"], res[True]["frames"]
    assert off.shape == on.shape                                         # same timeline
    assert torch.equal(off[:124], on[:124])                              # clip 1 is never changed
    assert torch.equal(res[False]["audio"]["waveform"], res[True]["audio"]["waveform"])

def test_continuation_anchor_uses_first_clip_and_preserves_masked_av():
    class Model:
        def clone(self):
            return Model()

        def get_model_object(self, name):
            assert name == "latent_format"
            return types.SimpleNamespace(process_in=lambda x: x * 2)

        def set_model_sampler_post_cfg_function(self, fn, disable_cfg1_optimization):
            self.hook = fn

    model = Model()
    anchor = pkg.SmartH3ContinuationAnchor()
    first = clip()
    assert "enabled" not in anchor.INPUT_TYPES()["required"]
    passed_model, passed_latent = anchor.patch(model, masked_latent=first)
    assert passed_model is model and passed_latent is first
    assert anchor.check_lazy_status(masked_latent=first, first_clip=None) == []
    root = first["samples"][0]
    root.zero_()
    root[:, :, :-12] = 100  # exclude the opening from the anchor
    root[:, :, -12::5] = 2
    masked, _ = core.SmartH3GeneratedAVMaskedContext().prepare(clip(), first)
    assert anchor.check_lazy_status(masked_latent=masked, first_clip=None) == ["first_clip"]
    assert anchor.check_lazy_status(masked_latent=masked, first_clip=None, strength=0) == []
    assert anchor.check_lazy_status(masked_latent=masked) == []
    passed_model, passed_latent = anchor.patch(model, masked_latent=masked, strength=0)
    assert passed_model is model and passed_latent is masked
    video, sound = masked["samples"].unbind()
    prediction = video.clone()
    prediction[:, :, 12:] = torch.randn_like(video[:, :, 12:]) * 4 + 10
    args = {"denoised": NT((prediction, sound)), "model_options": {
        "transformer_options": {"sample_sigmas": torch.tensor([1., 0.5, 0.])}},
        "sigma": torch.tensor([1.])}
    assert anchor.patch(model, first, masked, 0) == (model, masked)
    for mode in ("full", "contrast_only"):
        patched, returned = anchor.patch(model, first, masked, 1, mode)
        assert returned is masked and not hasattr(model, "hook")
        adjusted, audio = patched.hook(args).unbind()
        assert audio is sound and torch.equal(adjusted[:, :, :12], prediction[:, :, :12])
        # A constant anchor still has upstream's 1e-5 floor for std and HF.
        assert adjusted[:, :, 20:].std(dim=(-2, -1)).max() < 2e-5
        if mode == "full":
            assert (adjusted[:, :, 20::5] - 4).abs().max() < 6e-5
            assert adjusted[:, :, 21::5].abs().max() < 6e-5
        else:
            # For a flat reference at full strength, the four-frame tokens
            # converge to their 3-tap temporal mean. Tokens 14 and 16
            # are neighbours in this phase because token 15 is single-frame.
            means = prediction.mean((-2, -1))
            expected = 0.25 * means[:, :, 13] + 0.50 * means[:, :, 14] + 0.25 * means[:, :, 16]
            torch.testing.assert_close(adjusted[:, :, 14].mean((-2, -1)), expected)
    mask = masked["noise_mask"].unbind()[0]
    mask[:, :, 15, 0, 0] = 0
    try:
        anchor.patch(model, first, masked)
    except ValueError as error:
        assert "frozen video prefix" in str(error)
    else:
        raise AssertionError("A partial spatial mask was accepted")


def test_anchor_weights_follow_separate_mean_and_detail_schedules():
    from math import isclose
    math_module = importlib.import_module(pkg.__name__ + ".h3_anchor_math")
    for progress, mean, detail in ((0, .7, .7), (.75, .7, .7), (.875, .6475, .525), (1, .595, .35)):
        actual_mean, actual_detail = math_module._schedule_weights(.7, progress)
        assert isclose(actual_mean, mean) and isclose(actual_detail, detail)


def test_ultimate_upscale_locks_refined_prefix_before_sampling():
    module = importlib.import_module(pkg.__name__ + ".h3_ultimate_upscale")
    node = module.SmartH3UltimateUpscaleContinuation()
    previous = clip(T=67, A=377)
    source = clip(T=67, A=377)["samples"]
    prefix = "SmartProjects/Chunked refine/clip"
    io.SmartH3MotionContextSaveLatent().save(previous, prefix, 1)
    backend = mock.Mock()
    backend.compute_segments.return_value = ([(0, 0, 60, 204), (55, 187, 67, 226)], 226)
    backend.audio_range.side_effect = lambda start, end: (round(start * 5 / 3), round(end * 5 / 3))
    backend.upscale_latent.side_effect = lambda video, params: (video.clone(), None, None)

    def sample(piece, *args):
        video, audio = piece["samples"].tensors
        if "noise_mask" in piece:
            video_mask, audio_mask = piece["noise_mask"].tensors
            assert torch.count_nonzero(video_mask[:, :, :12]) == 0
            assert torch.count_nonzero(audio_mask[..., :65]) == 0
            assert torch.equal(video[:, :, :12], previous["samples"][0][:, :, -12:])
            assert torch.equal(audio[..., :65], previous["samples"][1][..., -65:])
        return NT((video + 1, audio + 1))

    backend.sample_piece.side_effect = sample
    backend.temporal_append.side_effect = lambda v, a, cv, ca, i, k, f: (
        (cv, ca) if i == 0 else (torch.cat((v[:, :, :k], cv), 2),
                                 torch.cat((a[..., :round(f * 5 / 3)], ca), -1))
    )
    with mock.patch.object(module, "_ultimate_upscale", return_value=backend):
        output, filename, index = node.refine(
            object(), [], {"samples": NT(source)}, object(), object(), object(),
            1.0, {}, {"chunk_length": 204, "temporal_overlap": 17, "anchor_strength": 0.999},
            "Chunked refine", 2,
        )
    assert (filename, index) == (prefix, 2)
    assert "noise_mask" not in backend.sample_piece.call_args_list[1].args[0]
    assert backend.anchor_conditioning.call_count == 1
    video, audio = output["samples"].tensors
    assert torch.equal(video[:, :, :12], previous["samples"][0][:, :, -12:])
    assert torch.equal(audio[..., :65], previous["samples"][1][..., -65:])
    assert torch.equal(audio[..., 65:], source[1][..., 65:])

    # Keystone must be applied to every chunk without losing the AV overlap mask.
    anchor_model = object()
    with mock.patch.object(module, "_ultimate_upscale", return_value=backend), mock.patch.object(
        module, "apply_keystone", side_effect=lambda m, p, r, a, b: (anchor_model, p),
    ) as keystone:
        anchored, _, _ = node.refine(
            object(), [], {"samples": NT(source)}, object(), object(), object(),
            1.0, {}, {"chunk_length": 204, "temporal_overlap": 17, "anchor_strength": 0.999},
            "Chunked refine", 2, clip_mode="Keystone Attention", keystone_balance=10,
        )
    assert keystone.call_count == 2
    for call in keystone.call_args_list:
        assert torch.equal(call.args[2]["samples"][0], previous["samples"][0])
        assert call.args[3:] == (True, 10)
    for call in backend.sample_piece.call_args_list[-2:]:
        assert call.args[2] is anchor_model
    assert torch.equal(anchored["samples"].tensors[0][:, :, :12], previous["samples"][0][:, :, -12:])
    assert torch.equal(anchored["samples"].tensors[1][..., :65], previous["samples"][1][..., -65:])

    # Later clips retain clip 1 as the appearance reference and cache dependency.
    io.SmartH3MotionContextSaveLatent().save(previous, prefix, 2)
    with mock.patch.object(module, "_ultimate_upscale", return_value=backend), mock.patch.object(
        module, "apply_keystone", side_effect=lambda m, p, r, a, b: (m, p),
    ) as keystone:
        node.refine(
            object(), [], {"samples": NT(source)}, object(), object(), object(),
            1.0, {}, {"chunk_length": 204, "temporal_overlap": 17, "anchor_strength": 0.999},
            "Chunked refine", 3, clip_mode="Keystone Attention",
        )
    assert torch.equal(keystone.call_args.args[2]["samples"][0], previous["samples"][0])
    stamps = node.IS_CHANGED("Chunked refine", 3, clip_mode="Keystone Attention")
    assert {pathlib.Path(stamp[0]).name for stamp in stamps} == {"clip_00001.safetensors", "clip_00002.safetensors"}

    # Preserve the original 39/17 chain: hold 7 latent steps, regenerate 5.
    def sample_released(piece, *args):
        video, audio = piece["samples"].tensors
        if "noise_mask" in piece:
            mask, audio_mask = piece["noise_mask"].tensors
            assert torch.count_nonzero(mask[:, :, :7]) == 0
            assert torch.all(mask[:, :, 7:] == 1)
            assert torch.count_nonzero(audio_mask[..., :65]) == 0
            assert torch.equal(video[:, :, :7], previous["samples"][0][:, :, -12:-5])
            assert torch.equal(video[:, :, 7:12], source[0][:, :, 7:12])
        return NT((video + 1, audio + 1))

    backend.sample_piece.side_effect = sample_released
    with mock.patch.object(module, "_ultimate_upscale", return_value=backend), mock.patch.object(
        module, "apply_keystone", side_effect=lambda m, p, r, a, b: (m, p),
    ):
        released, _, _ = node.refine(
            object(), [], {"samples": NT(source), "smart_h3_overlap": (39, 17)},
            object(), object(), object(), 1.0, {},
            {"chunk_length": 204, "temporal_overlap": 17, "anchor_strength": 0.999},
            "Chunked refine", 2, clip_mode="Keystone Attention",
        )
    assert released["smart_h3_overlap"] == (39, 17)
    video, audio = released["samples"].tensors
    assert torch.equal(video[:, :, :7], previous["samples"][0][:, :, -12:-5])
    assert torch.equal(video[:, :, 7:12], source[0][:, :, 7:12] + 1)
    assert torch.equal(audio[..., :65], previous["samples"][1][..., -65:])


def test_project_upscale_saves_in_order_and_rejects_unsafe_projects():
    module = importlib.import_module(pkg.__name__ + ".h3_project_upscale")
    node = module.SmartH3ProjectUpscale()
    save = io.SmartH3MotionContextSaveLatent().save
    sources = [clip(), clip(), clip()]
    sources[1]["smart_h3_overlap"] = (39, 17)
    for index, latent in enumerate(sources, 1):
        save(latent, "SmartProjects/Batch source/clip", index)
    calls = []
    settings = {"latent_upscale_param": {"width": 128, "height": 96}}

    def refine(latent, project_name, clip_number, **settings):
        calls.append(clip_number)
        assert settings["clip_mode"] == "Keystone Attention"
        assert latent["samples"].is_nested
        assert "noise_mask" not in latent
        assert tuple(latent.get("smart_h3_overlap", ())) == sources[clip_number - 1].get("smart_h3_overlap", ())
        assert torch.equal(latent["samples"].tensors[0], sources[clip_number - 1]["samples"][0])
        if clip_number > 1:
            previous = module._slot_path(module._project_prefix(project_name), clip_number - 1)
            assert previous.is_file()
        return latent, "unused", clip_number

    with mock.patch.object(module.comfy.utils, "ProgressBar", create=True), mock.patch.object(
        module.memory, "throw_exception_if_processing_interrupted", create=True,
    ), mock.patch.object(module.SmartH3UltimateUpscaleContinuation, "refine", side_effect=refine):
        project, last = node.upscale("Batch source", "Batch refined", **settings)
        assert project == "Batch refined" and last.endswith("clip_00003.safetensors")
        assert calls == [1, 2, 3]
        calls.clear()
        folder = str(module._slot_path("SmartProjects/Batch source/clip", 1).parent)
        node.upscale(folder, "Batch refined", **settings)
        assert calls == []
        node.upscale(folder, "Batch refined", resume=False, **settings)
        assert calls == [1, 2, 3]
        calls.clear()
        middle = module._slot_path("SmartProjects/Batch refined/clip", 2)
        middle.write_bytes(b"interrupted save")
        node.upscale(folder, "Batch refined", **settings)
        assert calls == [2, 3]
        calls.clear()
        # Old all-39-locked outputs must be invalidated on resume.
        save({"samples": sources[1]["samples"]}, "SmartProjects/Batch refined/clip", 2)
        node.upscale(folder, "Batch refined", **settings)
        assert calls == [2, 3]
        calls.clear()
        with mock.patch.object(module.SmartH3UltimateUpscaleContinuation, "refine", side_effect=[
            (sources[0], "unused", 1), RuntimeError("sampling failed"),
        ]):
            try:
                node.upscale("Batch source", "Batch interrupted", **settings)
                assert False, "Sampling failure must propagate"
            except RuntimeError as error:
                assert str(error) == "sampling failed"
            assert module._slot_path("SmartProjects/Batch interrupted/clip", 1).is_file()
            assert not module._slot_path("SmartProjects/Batch interrupted/clip", 2).exists()
        node.upscale("Batch source", "Batch interrupted", **settings)
        assert calls == [2, 3]
    for source, destination in [("Batch source", "Batch source"), ("Batch interrupted", "Batch source")]:
        if destination != source:
            save(sources[0], "SmartProjects/Batch source/clip", 4)
        try:
            node.upscale(source, destination, **settings)
            assert False, "Unsafe output must be rejected"
        except ValueError:
            pass
    save(sources[0], "SmartProjects/Batch gap/clip", 2)
    try:
        module._source_clips("Batch gap")
        assert False, "Missing clip 1 must be rejected"
    except ValueError:
        pass


def test_upscale_benchmark_repeats_same_clip_and_anchors_without_saving_latents():
    module = importlib.import_module(pkg.__name__ + ".h3_upscale_benchmark")
    save = io.SmartH3MotionContextSaveLatent().save
    source = clip()
    source["smart_h3_overlap"] = (39, 17)
    for index in (1, 2):
        save(source, "SmartProjects/Benchmark source/clip", index)
    anchor, = save(clip(), "SmartProjects/Benchmark anchors/clip", 1)
    stamp = module._stamp(pathlib.Path(anchor))
    noise = types.SimpleNamespace(seed=1234)
    with mock.patch.object(module, "_synchronize"), mock.patch.object(
        module.memory, "throw_exception_if_processing_interrupted", create=True,
    ), mock.patch.object(module.memory, "unload_all_models", create=True), mock.patch.object(
        module.memory, "soft_empty_cache", create=True,
    ), mock.patch.object(module, "perf_counter", side_effect=[0, 10, 10, 30, 30, 52, 52, 64]), mock.patch.object(
        module.SmartH3UltimateUpscaleContinuation, "refine", return_value=(source, "unused", 2),
    ) as refine:
        result = module.SmartH3UpscaleBenchmark().benchmark(
            "Benchmark source", "Benchmark anchors", 2,
            {"chunk_length": 204, "temporal_overlap": 17, "anchor_strength": .999},
            noise=noise, latent_upscale_param={"width": 128, "height": 96},
        )
    calls = [call.kwargs for call in refine.call_args_list]
    assert [call["temporal_split_param"]["chunk_length"] for call in calls] == [136, 204, 204, 136]
    assert all(call["noise"] is noise and call["project_name"] == "Benchmark anchors" for call in calls)
    assert all(call["clip_number"] == 2 and call["clip_mode"] == "Keystone Attention" for call in calls)
    assert all(call["latent"]["smart_h3_overlap"] == [39, 17] for call in calls)
    assert module._stamp(pathlib.Path(anchor)) == stamp
    assert not pathlib.Path(anchor).with_name("clip_00002.safetensors").exists()
    assert "Median 136: 11.000" in result["result"][0]
    assert "Median 204: 21.000" in result["result"][0]
    folder = pathlib.Path(anchor).parent.parent / "Benchmarks"
    reports = list(folder.glob("chunk-benchmark-*.json"))
    assert len(reports) == 1
    assert module.json.loads(reports[0].read_text())["resume"] is False


def test_chain_settings_controls_are_cacheable_and_have_no_attempt_tracking():
    module = importlib.import_module(pkg.__name__ + ".h3_chain_settings")
    node = module.SmartH3ChainSettings()
    args = ("Simple controls", 1, "opening scene", 123, "regenerate")
    first = node.resolve(*args)["result"]
    assert first == node.resolve(*args)["result"]
    assert first[:6] == (True, "Simple controls", 123, 1, 0, 1)
    assert len(first) == 6 and not hasattr(node, "IS_CHANGED")
    rerun = node.resolve("Simple controls", 1, "opening scene", 456, "rerun", action_revision=1)["result"]
    assert rerun[0] is False and rerun[2] == 456
    state = module.read_project("Simple controls")
    assert state["last_seed"] == 456
    assert state["previous_seed"] == 123
    node.resolve("Simple controls", 1, "opening scene", 456, "rerun", action_revision=2)
    assert module.read_project("Simple controls")["previous_seed"] == 123
    assert "seed_mode" not in node.INPUT_TYPES()["required"]
    assert "generation_revision" not in node.RETURN_NAMES
    for mode in ("regenerate", "continue", "cut"):
        manual = node.resolve("Manual controls", 2, "manual scene", 123, mode, use_llm=False)["result"]
        assert manual[0] is False and manual[2:4] == (123, 2)
        assert manual[4] == (0 if mode == "cut" else 39)
        assert node.resolve("Automatic controls", 2, "scene", 123, mode, use_llm=True)["result"][0] is True
    assert node.resolve("Manual first clip", 1, "opening", 123, "regenerate", use_llm=False)["result"][:5] == (
        False, "Manual first clip", 123, 1, 0)
    assert "attempts" not in state["clips"]["1"] and "status" not in state["clips"]["1"]
    assert "chain_settings" not in pkg.SmartH3ProjectContinuation.INPUT_TYPES()["optional"]
    assert pkg.SmartH3ProjectClip().load("absent scene", 9, context_length=0) == (None,)


@mock.patch.object(stream, "_encode_stream", capture_stream)
def test_mixed_cuts_continue_through_save_combine_and_project_upscale():
    from safetensors import safe_open
    settings_module = importlib.import_module(pkg.__name__ + ".h3_chain_settings")
    upscale = importlib.import_module(pkg.__name__ + ".h3_project_upscale")
    ultimate = importlib.import_module(pkg.__name__ + ".h3_ultimate_upscale")
    name = "Mixed scenes"
    sources = []
    for index, mode, context, anchor in [(1, "regenerate", 0, 1), (2, "continue", 39, 1),
                                         (3, "cut", 0, 3), (4, "continue", 39, 3)]:
        result = settings_module.SmartH3ChainSettings().resolve(
            name, index, f"scene {index}", index, mode, context, anchor)["result"]
        target = clip(T=27, A=150)
        prepared = pkg.SmartH3ProjectContinuation().prepare(
            object(), target, name, index, context_length=context, clip_mode="Disabled",
            anchor_clip=anchor, drop_last=17)
        latent = prepared[1]
        sources.append(latent)
        saved, = io.SmartH3MotionContextSaveLatent().save(latent, prepared[3], prepared[4], f"prompt {index}")
        with safe_open(saved, framework="pt", device="cpu") as file:
            import json
            assert json.loads(file.metadata()["smart_h3_overlap"]) == [context, 17 if context else 0]
            assert json.loads(file.metadata()["smart_h3_anchor_clip"]) == anchor
    pkg.SmartH3CombineLatentsToVideo().combine(_VideoVAE(), _AudioVAE(), name, context_frames=39)
    assert len(capture_stream.last["frames"]) == 282
    third = core._decode_h3_video_cpu(_VideoVAE(), sources[2]["samples"][0])
    torch.testing.assert_close(capture_stream.last["frames"][141:150], third[:9])

    backend = mock.Mock()
    backend.compute_segments.return_value = ([(0, 0, 27, 90)], 90)
    backend.audio_range.return_value = (0, 150)
    backend.upscale_latent.side_effect = lambda video, params: (video.clone(), None, None)
    masks = []

    def sample(piece, *args):
        masks.append("noise_mask" in piece)
        video, audio = piece["samples"].tensors
        return NT((video + 1, audio))

    backend.sample_piece.side_effect = sample
    backend.temporal_append.side_effect = lambda v, a, cv, ca, *args: (cv, ca)
    with mock.patch.object(ultimate, "_ultimate_upscale", return_value=backend), mock.patch.object(
        ultimate, "apply_keystone", side_effect=lambda m, p, r, *args: (m, p),
    ) as anchor_patch, mock.patch.object(upscale.comfy.utils, "ProgressBar", create=True), mock.patch.object(
        upscale.memory, "throw_exception_if_processing_interrupted", create=True,
    ):
        upscale.SmartH3ProjectUpscale().upscale(
            name, "Mixed refined", model=object(), conditioning=[], noise=object(), sampler=object(),
            sigmas=object(), cfg=1, latent_upscale_param={"width": 128, "height": 96},
            temporal_split_param={"chunk_length": 136, "temporal_overlap": 17, "anchor_strength": .999})
    assert masks == [False, True, False, True]
    assert anchor_patch.call_count == 2
    refined_third, = io.SmartH3MotionContextLoadLatent().load("SmartProjects/Mixed refined", 3)
    torch.testing.assert_close(anchor_patch.call_args.args[2]["samples"][0], refined_third["samples"][0])
    pkg.SmartH3CombineLatentsToVideo().combine(_VideoVAE(), _AudioVAE(), "Mixed refined", context_frames=39)
    assert len(capture_stream.last["frames"]) == 282


if __name__ == "__main__":
    import traceback
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print("PASS", name)
        except Exception:
            failed += 1; print("FAIL", name); traceback.print_exc()
    shutil.rmtree(OUT, ignore_errors=True)
    print("\n%d passed, %d failed" % (len(tests) - failed, failed))

    sys.exit(1 if failed else 0)
