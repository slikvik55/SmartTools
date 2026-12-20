"""Compare temporal chunk sizes using one saved clip and fixed anchors."""

import json
import logging
from statistics import median
from time import perf_counter, time_ns

import torch
from safetensors import safe_open

import comfy.model_management as memory
from comfy.nested_tensor import NestedTensor
from .h3_latent_convert import SmartH3LatentToAV
from .h3_mc_latent_io import SmartH3MotionContextLoadLatent
from .h3_project_continuation import _project_prefix, _slot_path
from .h3_project_upscale import _BATCH_LOCK, _source_clips
from .h3_project_video import _stamp
from .h3_ultimate_upscale import SmartH3UltimateUpscaleContinuation


def _synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class SmartH3UpscaleBenchmark:
    CATEGORY = "slikvik/H3"
    FUNCTION = "benchmark"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_NODE = True
    DESCRIPTION = "Benchmark one saved clip with 136/204/204/136 frame chunks. Every run refines afresh with the same seed and saved anchors. Times upscale and sampling, excluding decoding and output encoding."

    @classmethod
    def INPUT_TYPES(cls):
        inputs = SmartH3UltimateUpscaleContinuation.INPUT_TYPES()
        required = {k: v for k, v in inputs["required"].items() if k != "latent"}
        required["source_project"] = ("STRING", {"default": "My Project"})
        required["project_name"] = ("STRING", {"default": "My Project_refined",
            "tooltip": "Existing refined project supplying the previous overlap and clip-1 Keystone anchor."})
        required["clip_number"] = ("INT", {"default": 2, "min": 1, "max": 9999})
        optional = dict(inputs["optional"])
        optional["clip_mode"] = (["Disabled", "Keystone Attention"], {"default": "Keystone Attention"})
        return {"required": required, "optional": optional}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def benchmark(self, source_project, project_name, clip_number, temporal_split_param, **settings):
        paths = _source_clips(source_project)
        if clip_number > len(paths):
            raise ValueError(f"Source project contains only {len(paths)} clips.")
        source = paths[clip_number - 1]
        prefix = _project_prefix(project_name)
        with safe_open(str(source), framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
        context = json.loads(metadata.get("smart_h3_overlap", "[39, 0]"))[0]
        anchor = json.loads(metadata.get("smart_h3_anchor_clip", "1"))
        dependencies = {source}
        if clip_number > 1 and context:
            dependencies.add(_slot_path(prefix, clip_number - 1))
            if settings.get("clip_mode", "Keystone Attention") == "Keystone Attention":
                dependencies.add(_slot_path(prefix, anchor))
        stamps = {path: _stamp(path) for path in dependencies}
        loaded, = SmartH3MotionContextLoadLatent().load(str(source))
        latent, = SmartH3LatentToAV().convert(loaded)
        del loaded
        for key in ("smart_h3_overlap", "smart_h3_anchor_clip"):
            if key in metadata:
                latent[key] = json.loads(metadata[key])
        settings.setdefault("clip_mode", "Keystone Attention")
        results = []
        if not _BATCH_LOCK.acquire(blocking=False):
            raise RuntimeError("Another H3 project upscale is running. Wait for it to finish.")
        try:
            for chunk in (136, 204, 204, 136):
                memory.throw_exception_if_processing_interrupted()
                if any(_stamp(path) != stamp for path, stamp in stamps.items()):
                    raise RuntimeError("Source or refined anchors changed during the benchmark.")
                # Give each candidate the same unloaded model starting state.
                memory.unload_all_models()
                memory.soft_empty_cache()
                _synchronize()
                split = dict(temporal_split_param, chunk_length=chunk)
                candidate = dict(latent, samples=NestedTensor(tuple(t.clone() for t in latent["samples"].tensors)))
                logging.info("H3 chunk benchmark: run %d/4, %d frames", len(results) + 1, chunk)
                start = perf_counter()
                refined, _, _ = SmartH3UltimateUpscaleContinuation().refine(
                    latent=candidate, project_name=project_name, clip_number=clip_number,
                    temporal_split_param=split, **settings)
                _synchronize()
                elapsed = perf_counter() - start
                del refined, candidate
                results.append({"chunk_frames": chunk, "seconds": elapsed})
                logging.info("H3 chunk benchmark: %d frames took %.3f seconds", chunk, elapsed)
            if any(_stamp(path) != stamp for path, stamp in stamps.items()):
                raise RuntimeError("Source or refined anchors changed during the benchmark.")
            medians = {chunk: median(r["seconds"] for r in results if r["chunk_frames"] == chunk)
                       for chunk in (136, 204)}
            winner = min(medians, key=medians.get)
            gain = (max(medians.values()) / min(medians.values()) - 1) * 100
            report = "\n".join([
                f"Source {source}, clip {clip_number}",
                "Fresh refinement on every run, resume disabled.",
                "Includes latent upscale, anchor loading, sampling and model transfers.",
                "Excludes source loading, text encoding, VAE decoding and saving the film.",
                *[f"Run {i}: {r['chunk_frames']} frames, {r['seconds']:.3f} seconds"
                  for i, r in enumerate(results, 1)],
                *[f"Median {chunk}: {seconds:.3f} seconds" for chunk, seconds in medians.items()],
                f"Faster setting {winner} frames, {gain:.1f}% higher throughput.",
            ])
            folder = _slot_path(_project_prefix("Benchmarks"), 1).parent
            folder.mkdir(parents=True, exist_ok=True)
            destination = folder / f"chunk-benchmark-{time_ns()}.json"
            destination.write_text(json.dumps({
                "source": str(source), "anchor_project": project_name, "clip_number": clip_number,
                "resume": False, "seed": settings["noise"].seed,
                "latent_upscale_param": settings["latent_upscale_param"],
                "temporal_split_param": temporal_split_param,
                "clip_mode": settings["clip_mode"], "keystone_balance": settings.get("keystone_balance", 10),
                "runs": results, "median_seconds": medians, "report": report,
            }, indent=2), encoding="utf-8")
            report += f"\nResults saved to {destination}"
            logging.info(report)
            return {"ui": {"text": [report]}, "result": (report,)}
        finally:
            _BATCH_LOCK.release()
