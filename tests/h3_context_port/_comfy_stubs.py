"""Isolated ComfyUI stand-ins; never write to the installed ComfyUI output folder."""
import os, re, sys, tempfile, types
import torch

OUT = tempfile.mkdtemp(prefix="h3_tests_")


class NestedTensor:
    is_nested = True
    def __init__(self, tensors): self.tensors = list(tensors)
    def unbind(self): return self.tensors


class MiniMaxH3Model:
    def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None,
                denoise_mask=None, audio_denoise_mask=None, **kwargs): pass


def _get_save_image_path(prefix, output_dir, *a):
    sub, name = os.path.dirname(os.path.normpath(prefix)), os.path.basename(os.path.normpath(prefix))
    full = os.path.join(output_dir, sub); os.makedirs(full, exist_ok=True)
    nums = [int(m.group(1)) for f in os.listdir(full) for m in [re.match(re.escape(name) + r"_(\d+)_", f)] if m]
    return full, name, (max(nums) + 1 if nums else 1), sub, prefix


def install():
    mods = {
        "comfy": {"__path__": []}, "comfy.nested_tensor": {"NestedTensor": NestedTensor},
        "comfy.utils": {"common_upscale": lambda s, w, h, m, c: torch.nn.functional.interpolate(s, size=(h, w))},
        "comfy.model_management": {"soft_empty_cache": lambda *a, **k: None},
        "comfy.ldm": {"__path__": []}, "comfy.ldm.minimax": {"__path__": []},
        "comfy.ldm.minimax.model": {"MiniMaxH3Model": MiniMaxH3Model},
        "folder_paths": {"get_output_directory": lambda: OUT, "get_save_image_path": _get_save_image_path},
        "node_helpers": {}, "nodes": {"NODE_CLASS_MAPPINGS": {}},
    }
    for name, attrs in mods.items():
        m = sys.modules.get(name) or types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
    for name in ("comfy.nested_tensor", "comfy.utils", "comfy.model_management", "comfy.ldm",
                 "comfy.ldm.minimax", "comfy.ldm.minimax.model"):
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, sys.modules[name])
    return True


install()
