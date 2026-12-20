#
# SmartLLM.py
#
# Local HF vision-language models (AutoProcessor + AutoModelForImageTextToText)
# from a safetensors snapshot folder. Qwen3-VL and Gemma 4 are supported paths.
#

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import h3_api
from .h3_prompt_files import read_prompt_file
from .llm_prompt_utils import parse_output_replacements, apply_output_replacements

logger = logging.getLogger(__name__)

DEFAULT_MEGAPIXELS = 0.3
MEGAPIXELS_INPUT = ("FLOAT", {
    "default": DEFAULT_MEGAPIXELS, "min": 0.0, "max": 100.0, "step": 0.01,
    "tooltip": "Maximum megapixels per image or video frame. Preserves aspect ratio. 0 keeps the original size.",
})

CLEAR_VRAM_INPUT = ("BOOLEAN", {
    "default": False,
    "tooltip": "Offload ComfyUI models and clear unused GPU memory before each LLM execution, "
               "including cached local models and API requests on a shared GPU.",
})

_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}

# Soft cap when max_video_frames=0 (use-all). Full VHS batches at 30fps easily
# hang/OOM Qwen3-VL with no Comfy progress updates.
_SAFE_MAX_VIDEO_FRAMES = 64


def _require_transformers():
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as e:
        raise RuntimeError(
            "SmartLLM requires the `transformers` package (and usually `accelerate` for CUDA). "
            "Install with: pip install -r requirements-llm.txt (or pip install \"transformers>=5.5.0\" safetensors accelerate)"
        ) from e
    return AutoModelForImageTextToText, AutoProcessor


def _validate_model_folder(model_folder: str) -> str:
    root = Path(os.path.expanduser(os.path.expandvars(model_folder.strip())))
    if not root.is_dir():
        raise FileNotFoundError(
            f"SmartLLM: model_folder is not a directory: {model_folder!r} (resolved: {root})"
        )
    if not (root / "config.json").is_file():
        raise FileNotFoundError(
            f"SmartLLM: missing config.json under model_folder: {root}. "
            "Use a full Hugging Face model snapshot (config + tokenizer + safetensors)."
        )
    st = list(root.glob("*.safetensors"))
    has_index = (root / "model.safetensors.index.json").is_file()
    if not st and not has_index:
        raise FileNotFoundError(
            f"SmartLLM: no *.safetensors and no model.safetensors.index.json in {root}. "
            "Download the full checkpoint weights into this folder."
        )
    return str(root.resolve())


def _comfy_image_to_pil(image: torch.Tensor, megapixels: float = 0) -> Any:
    if image.ndim != 4:
        raise ValueError(f"SmartLLM: expected IMAGE batch (B,H,W,C), got shape {tuple(image.shape)}")
    return _frame_tensor_to_pil(image[0], megapixels)


def _frame_tensor_to_pil(frame: torch.Tensor, megapixels: float = 0) -> Any:
    from PIL import Image

    arr = frame.detach().cpu().clamp(0.0, 1.0).numpy()
    rgb = (arr * 255.0).round().astype(np.uint8)
    if rgb.ndim == 2:
        image = Image.fromarray(rgb, mode="L").convert("RGB")
    elif rgb.shape[-1] == 4:
        image = Image.fromarray(rgb, mode="RGBA").convert("RGB")
    else:
        image = Image.fromarray(rgb, mode="RGB")
    if megapixels > 0:
        budget = max(1, int(round(megapixels * 1_000_000)))
        width, height = image.size
        if width * height > budget:
            scale = (budget / (width * height)) ** 0.5
            new_width = min(budget, max(1, int(width * scale)))
            new_height = min(budget // new_width, max(1, int(height * scale)))
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return image


def _even_frame_indices(n: int, max_frames: int) -> list[int]:
    if max_frames <= 0 or n <= max_frames:
        return list(range(n))
    if max_frames == 1:
        return [n // 2]
    return [int(round(i * (n - 1) / (max_frames - 1))) for i in range(max_frames)]


def _resolve_video_frame_budget(total_frames: int, max_video_frames: int) -> int:
    """Return effective max frames to keep (always >= 1 when total_frames >= 1)."""
    n = int(total_frames)
    req = int(max_video_frames)
    if req > 0:
        return min(n, req)
    if n > _SAFE_MAX_VIDEO_FRAMES:
        logger.warning(
            "SmartLLM: video has %d frames and max_video_frames=0 (use all). "
            "Capping to %d evenly spaced frames to avoid long hangs / VRAM blowups. "
            "Raise max_video_frames explicitly if you really want more (also limit upstream "
            "with VHS frame_load_cap).",
            n,
            _SAFE_MAX_VIDEO_FRAMES,
        )
        return _SAFE_MAX_VIDEO_FRAMES
    return n


def _comfy_batch_to_pils(image: torch.Tensor, max_frames: int = 0, megapixels: float = 0) -> list[Any]:
    """Convert IMAGE batch to PIL frames, subsampling tensor indices first when capped."""
    if image.ndim != 4:
        raise ValueError(f"SmartLLM: expected IMAGE batch (B,H,W,C), got shape {tuple(image.shape)}")
    n = int(image.shape[0])
    if n < 1:
        raise ValueError("SmartLLM: video IMAGE batch is empty.")
    budget = _resolve_video_frame_budget(n, max_frames)
    idxs = _even_frame_indices(n, budget)
    _throw_if_interrupted()
    pils: list[Any] = []
    for i in idxs:
        pils.append(_frame_tensor_to_pil(image[i], megapixels))
        if len(pils) % 16 == 0:
            _throw_if_interrupted()
    if budget < n:
        logger.info("SmartLLM: using %d / %d video frames (even subsample).", budget, n)
    else:
        logger.info("SmartLLM: using all %d video frames.", n)
    return pils


def _throw_if_interrupted() -> None:
    try:
        import comfy.model_management as model_management

        model_management.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _generation_stopping_criteria() -> list[Any] | None:
    """Stop HF generate() when ComfyUI cancel is requested."""
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except ImportError:
        return None

    class _ComfyInterruptCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):  # noqa: ARG002
            try:
                import comfy.model_management as model_management

                return bool(model_management.processing_interrupted())
            except Exception:
                return False

    return StoppingCriteriaList([_ComfyInterruptCriteria()])


def _build_video_metadata(pil_video: list[Any], fps: float) -> Any:
    """Metadata for pre-sampled Comfy/VHS frames so Qwen3-VL/Gemma can build timestamps."""
    n = len(pil_video)
    fps_f = float(fps) if fps and fps > 0 else 30.0
    width = height = None
    if n and hasattr(pil_video[0], "size"):
        width, height = pil_video[0].size
    meta = {
        "total_num_frames": n,
        "fps": fps_f,
        "duration": float(n) / fps_f,
        "frames_indices": list(range(n)),
        "width": width,
        "height": height,
        "video_backend": "smartllm_presampled",
    }
    try:
        from transformers.video_utils import VideoMetadata

        return VideoMetadata(**meta)
    except Exception:
        return meta


def _pick_dtype():
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if hasattr(batch, "to"):
        return batch.to(device)
    if isinstance(batch, dict):
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                out[k] = v.to(device, non_blocking=device.type == "cuda")
            else:
                out[k] = v
        return out
    return batch


def _model_type_from_config(resolved_folder: str) -> str | None:
    cfg_path = Path(resolved_folder) / "config.json"
    try:
        with open(cfg_path, encoding="utf-8") as f:
            data = json.load(f)
        mt = data.get("model_type")
        return str(mt).lower() if mt else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def _load_gemma4_processor_composed(resolved_folder: str, local_files_only: bool) -> Any:
    """Build Gemma4Processor from sub-components when AutoProcessor cannot."""
    from transformers import AutoFeatureExtractor, AutoImageProcessor, AutoTokenizer, AutoVideoProcessor
    from transformers.processing_utils import ProcessorMixin

    try:
        from transformers.models.gemma4.processing_gemma4 import Gemma4Processor
    except ImportError as e:
        raise RuntimeError(
            "SmartLLM: this transformers build has no Gemma4Processor. "
            "Install transformers>=5.5.0 (see requirements-llm.txt)."
        ) from e

    kw = {"local_files_only": local_files_only}
    errs: list[str] = []

    def _step(name: str, fn):
        try:
            return fn()
        except Exception as ex:
            errs.append(f"{name}: {type(ex).__name__}: {ex}")
            raise

    try:
        tokenizer = _step(
            "AutoTokenizer",
            lambda: AutoTokenizer.from_pretrained(resolved_folder, padding_side="left", **kw),
        )
        image_processor = _step(
            "AutoImageProcessor",
            lambda: AutoImageProcessor.from_pretrained(resolved_folder, **kw),
        )
        feature_extractor = _step(
            "AutoFeatureExtractor",
            lambda: AutoFeatureExtractor.from_pretrained(resolved_folder, **kw),
        )
        video_processor = _step(
            "AutoVideoProcessor",
            lambda: AutoVideoProcessor.from_pretrained(resolved_folder, **kw),
        )
    except Exception as e:
        raise RuntimeError(
            "SmartLLM: could not assemble Gemma4Processor from this folder. "
            "Use a full Hugging Face snapshot (tokenizer, preprocessor_config.json, "
            "audio/video preprocessor configs as shipped with google/gemma-4-*). "
            f"Details:\n" + "\n".join(errs)
        ) from e

    proc = Gemma4Processor(
        feature_extractor=feature_extractor,
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    )
    if not isinstance(proc, ProcessorMixin):
        raise RuntimeError("SmartLLM: internal error — composed processor is not a ProcessorMixin.")
    return proc


def _load_processor(resolved_folder: str, local_files_only: bool = True) -> Any:
    """
    Load the multimodal processor. Do not pass tokenizer-only kwargs (e.g. padding_side)
    into AutoProcessor.from_pretrained — they are forwarded to AutoImageProcessor etc.
    and cause every sub-loader to fail, yielding a misleading 'Unrecognized processing class' error.
    """
    _, AutoProcessor = _require_transformers()
    from transformers.processing_utils import ProcessorMixin

    common = {"local_files_only": local_files_only}
    try:
        proc = AutoProcessor.from_pretrained(resolved_folder, **common)
    except ValueError as e:
        if "Unrecognized processing class" not in str(e):
            raise
        proc = None
    else:
        if isinstance(proc, ProcessorMixin):
            tok = getattr(proc, "tokenizer", None)
            if tok is not None and hasattr(tok, "padding_side"):
                tok.padding_side = "left"
            return proc
        proc = None

    mt = _model_type_from_config(resolved_folder)
    if mt == "gemma4":
        try:
            return _load_gemma4_processor_composed(resolved_folder, local_files_only)
        except RuntimeError:
            raise
        except Exception:
            pass
        try:
            from transformers.models.gemma4.processing_gemma4 import Gemma4Processor

            return Gemma4Processor.from_pretrained(resolved_folder, **common)
        except Exception as e2:
            raise RuntimeError(
                "SmartLLM: AutoProcessor failed for this folder and explicit Gemma4Processor "
                "loading also failed. Ensure the directory is a complete HF model snapshot."
            ) from e2

    raise RuntimeError(
        f"SmartLLM: could not load a processor from {resolved_folder!r} (model_type={mt!r}). "
        "Install transformers>=5.5.0 with Gemma 4 support and use a full checkpoint download."
    )


def _normalize_attn(value: str) -> str:
    v = (value or "sdpa").strip().lower()
    return v if v in ("sdpa", "eager", "flash_attention_2") else "sdpa"


def _flash_attn_usable() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return True


def _effective_attn_implementation(normalized: str) -> str:
    if normalized == "flash_attention_2":
        if not _flash_attn_usable():
            if torch.cuda.is_available():
                logger.warning(
                    "SmartLLM: flash_attention_2 requires the flash-attn package; using sdpa instead."
                )
                return "sdpa"
            logger.warning(
                "SmartLLM: flash_attention_2 requires CUDA; using eager instead."
            )
            return "eager"
    return normalized


def _free_cache_entry(cache_key: tuple[str, str, str]) -> None:
    entry = _CACHE.pop(cache_key, None)
    if not entry:
        return
    model = entry.get("model")
    processor = entry.get("processor")
    del model
    del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _normalize_device_placement(value: str) -> str:
    normalized = (value or "cuda").strip().lower()
    return normalized if normalized in ("cuda", "auto") else "cuda"


def _release_comfy_vram() -> None:
    if not torch.cuda.is_available():
        return
    try:
        import comfy.model_management as model_management

        model_management.unload_all_models()
        gc.collect()
        model_management.soft_empty_cache()
    except Exception as e:
        logger.warning(
            "SmartLLM: could not release Comfy-managed VRAM before LLM execution "
            "(%s: %s).",
            type(e).__name__,
            e,
        )


def _load_model(
    resolved_folder: str,
    attn_implementation: str = "sdpa",
    device_placement: str = "cuda",
    *,
    clear_vram_before_load: bool = False,
) -> tuple[Any, Any]:
    norm = _normalize_attn(attn_implementation)
    placement = _normalize_device_placement(device_placement)
    cache_key = (resolved_folder, norm, placement)
    if cache_key in _CACHE:
        if clear_vram_before_load:
            _release_comfy_vram()
        return _CACHE[cache_key]["model"], _CACHE[cache_key]["processor"]

    # Drop weights for any other model_folder so switching paths does not leave old models in VRAM.
    for k in list(_CACHE.keys()):
        if k[0] != resolved_folder:
            logger.info(
                "SmartLLM: unloading cached model for different model_folder %r (loading %r).",
                k[0],
                resolved_folder,
            )
            _free_cache_entry(k)

    # Only one cached model per folder: a different attn_implementation would otherwise
    # leave the previous model in _CACHE forever when Unload is OFF (2x+ VRAM, slower system).
    for k in list(_CACHE.keys()):
        if k[0] == resolved_folder and k != cache_key:
            logger.info(
                "SmartLLM: unloading previous cached weights for %r (cache key was %r, now %r).",
                resolved_folder,
                k[1],
                norm,
            )
            _free_cache_entry(k)

    AutoModelForImageTextToText, _ = _require_transformers()
    dtype = _pick_dtype()
    attn_eff = _effective_attn_implementation(norm)

    processor = _load_processor(resolved_folder, local_files_only=True)
    _release_comfy_vram()

    load_kw: dict[str, Any] = {
        "torch_dtype": dtype,
        "local_files_only": True,
    }
    if torch.cuda.is_available():
        load_kw["device_map"] = {"": 0} if placement == "cuda" else "auto"
        load_kw["attn_implementation"] = attn_eff
    else:
        load_kw["attn_implementation"] = attn_eff

    try:
        model = AutoModelForImageTextToText.from_pretrained(resolved_folder, **load_kw)
    except (TypeError, ValueError, ImportError, RuntimeError, OSError) as e:
        error_text = str(e).lower()
        if placement == "cuda" and (
            "out of memory" in error_text
            or "cuda error" in error_text
            or "not enough memory" in error_text
        ):
            raise RuntimeError(
                "SmartLLM: the checkpoint could not fit completely on the GPU with "
                "device_placement=cuda. Close other GPU workloads or select `auto` to permit "
                "CPU offload (which will be much slower)."
            ) from e
        if load_kw.pop("attn_implementation", None) is None:
            raise
        logger.warning(
            "SmartLLM: attn_implementation=%r failed (%s: %s); loading without attn_implementation.",
            attn_eff,
            type(e).__name__,
            e,
        )
        model = AutoModelForImageTextToText.from_pretrained(resolved_folder, **load_kw)
    if not torch.cuda.is_available():
        model = model.to("cpu")

    model.eval()
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        devices = sorted({str(device) for device in device_map.values()})
        logger.info("SmartLLM: HF device placement=%s; devices=%s", placement, ", ".join(devices))
        if any(device in ("cpu", "disk") for device in devices):
            logger.warning(
                "SmartLLM: the HF model is partly on %s; generation may be extremely slow. "
                "Use device_placement=cuda for an explicit all-GPU load.",
                ", ".join(device for device in devices if device in ("cpu", "disk")),
            )
    _CACHE[cache_key] = {"model": model, "processor": processor}
    return model, processor


def _image_tensor_cache_key(image: torch.Tensor | None) -> Any:
    if image is None:
        return None
    t = image.detach().cpu()
    return (tuple(t.shape), float(t.sum()), float(t.abs().sum()))


def _audio_cache_key(audio: dict[str, Any] | None) -> Any:
    if audio is None:
        return None
    waveform = audio.get("waveform") if isinstance(audio, dict) else None
    sample_rate = audio.get("sample_rate") if isinstance(audio, dict) else None
    if not torch.is_tensor(waveform):
        return ("invalid", sample_rate)
    try:
        rate_key: Any = int(sample_rate)
    except (TypeError, ValueError):
        rate_key = repr(sample_rate)
    t = waveform.detach().cpu()
    return (tuple(t.shape), rate_key, float(t.sum()), float(t.abs().sum()))


def _prepare_comfy_audio(
    audio: dict[str, Any] | None,
    target_sample_rate: int = 16000,
) -> tuple[torch.Tensor | None, float | None]:
    """Validate VHS/ComfyUI AUDIO and return mono [1,T] float32 audio plus source duration."""
    if audio is None:
        return None, None
    if not isinstance(audio, dict):
        raise ValueError("SmartLLM: AUDIO must be a dictionary with `waveform` and `sample_rate`.")
    waveform = audio.get("waveform")
    sample_rate = audio.get("sample_rate")
    if not torch.is_tensor(waveform) or waveform.ndim != 3:
        raise ValueError("SmartLLM: AUDIO `waveform` must be a tensor shaped [B,C,T].")
    if any(int(size) < 1 for size in waveform.shape):
        raise ValueError("SmartLLM: AUDIO waveform cannot be empty.")
    try:
        source_rate = int(sample_rate)
    except (TypeError, ValueError) as e:
        raise ValueError("SmartLLM: AUDIO `sample_rate` must be a positive integer.") from e
    if source_rate <= 0:
        raise ValueError("SmartLLM: AUDIO `sample_rate` must be a positive integer.")

    source_duration = float(waveform.shape[-1]) / float(source_rate)
    mono = waveform[0].detach().to(device="cpu", dtype=torch.float32).mean(dim=0, keepdim=True)
    mono = torch.nan_to_num(mono).clamp(-1.0, 1.0)
    target_rate = int(target_sample_rate)
    if source_rate != target_rate:
        target_samples = max(1, int(round(mono.shape[-1] * target_rate / source_rate)))
        mono = F.interpolate(
            mono.unsqueeze(0),
            size=target_samples,
            mode="linear",
            align_corners=False,
        ).squeeze(0)
    return mono.contiguous(), source_duration


def _prepare_processor_inputs(
    processor: Any,
    system_prompt: str,
    user_prompt: str,
    pil_images: list[Any],
    pil_video: list[Any] | None = None,
    video_fps: float | None = 30.0,
    audio_waveform: torch.Tensor | None = None,
    enable_thinking: bool = False,
) -> Any:
    """HF multimodal pattern: render chat as text, pass PIL images/videos into the processor."""
    messages: list[dict[str, Any]] = []
    sys_stripped = (system_prompt or "").strip()
    if sys_stripped:
        messages.append(
            {
                "role": "system",
                "content": [{"type": "text", "text": sys_stripped}],
            }
        )
    user_content: list[dict[str, Any]] = []
    for pil in pil_images:
        user_content.append({"type": "image", "image": pil})
    if pil_video:
        fps = float(video_fps) if video_fps and video_fps > 0 else 30.0
        # fps / sample_fps: temporal metadata for pre-sampled frame lists (Qwen3-VL / Gemma 4).
        video_content = {"type": "video", "video": pil_video}
        if video_fps is not None:
            video_content.update(fps=fps, sample_fps=fps)
        user_content.append(video_content)
    if audio_waveform is not None:
        user_content.append({"type": "audio", "audio": audio_waveform})
    user_content.append({"type": "text", "text": user_prompt or ""})
    messages.append({"role": "user", "content": user_content})

    chat_str = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
    )
    proc_kw: dict[str, Any] = {"text": chat_str, "return_tensors": "pt"}
    if pil_images:
        proc_kw["images"] = pil_images
    if pil_video:
        fps = float(video_fps) if video_fps and video_fps > 0 else 30.0
        proc_kw["videos"] = [pil_video]
        # Qwen3-VL reads fps from video_metadata for timestamp prompts; videos_kwargs
        # alone is not enough for pre-sampled frame lists (defaults to 24 with a warning).
        if video_fps is not None:
            proc_kw["video_metadata"] = [_build_video_metadata(pil_video, fps)]
        proc_kw["videos_kwargs"] = {"do_sample_frames": False}
        if video_fps is not None:
            proc_kw["videos_kwargs"]["fps"] = fps
    if audio_waveform is not None:
        proc_kw["audio"] = audio_waveform

    try:
        return processor(**proc_kw)
    except TypeError as e:
        msg = str(e).lower()
        if pil_video and "video_metadata" in msg:
            # Older processors: drop top-level video_metadata, keep videos_kwargs entry.
            proc_kw.pop("video_metadata", None)
            try:
                return processor(**proc_kw)
            except TypeError:
                pass
        if audio_waveform is not None and ("audio" in msg or "unexpected keyword" in msg):
            raise RuntimeError(
                "SmartLLM: this model's processor rejected audio input. Use an audio-capable "
                "checkpoint (for example Gemma 4 E2B, E4B, or 12B), or disconnect audio."
            ) from e
        if pil_video and ("videos" in msg or "unexpected keyword" in msg):
            raise RuntimeError(
                "SmartLLM: this model's processor rejected video inputs (`videos=`). "
                "Use a vision-language checkpoint with video support (e.g. Qwen3-VL or Gemma 4), "
                "or disconnect the `video` input."
            ) from e
        raise
    except Exception as e:
        if pil_video or audio_waveform is not None:
            raise RuntimeError(
                "SmartLLM: failed to process connected multimodal inputs. Ensure the checkpoint "
                "supports every connected modality and that media size fits memory. "
                f"Underlying error: {type(e).__name__}: {e}"
            ) from e
        raise


def _generate_text(
    model: Any,
    processor: Any,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    pil_images: list[Any] | None = None,
    pil_video: list[Any] | None = None,
    video_fps: float | None = 30.0,
    audio_waveform: torch.Tensor | None = None,
    do_sample: bool | None = None,
    enable_thinking: bool = False,
    temperature: float | None = None,
) -> str:
    """Run one shared local multimodal generation pass and decode only new tokens."""
    _throw_if_interrupted()
    inputs = _prepare_processor_inputs(
        processor,
        system_prompt,
        user_prompt,
        pil_images or [],
        pil_video=pil_video,
        video_fps=video_fps,
        audio_waveform=audio_waveform,
        enable_thinking=bool(enable_thinking),
    )
    device = next(model.parameters()).device
    inputs = _move_batch_to_device(inputs, device)
    input_len = int(inputs["input_ids"].shape[1])
    logger.info(
        "SmartLLM: generating (input_tokens=%d, max_new_tokens=%d)…",
        input_len,
        int(max_tokens),
    )
    if int(max_tokens) < 0:
        raise ValueError("SmartLLM: max_tokens must be zero or positive.")
    gen_kw: dict[str, Any] = dict(inputs)
    if int(max_tokens) > 0:
        gen_kw["max_new_tokens"] = int(max_tokens)
    else:
        # Override both HF's default 20-token max_length and checkpoint budgets.
        # EOS and ComfyUI interruption still stop generation normally.
        gen_kw.update(max_new_tokens=None, max_length=sys.maxsize)
    if do_sample is not None:
        gen_kw["do_sample"] = bool(do_sample)
    if temperature is not None:
        gen_kw["do_sample"] = temperature > 0
        if temperature > 0:
            gen_kw["temperature"] = float(temperature)
    stop = _generation_stopping_criteria()
    if stop is not None:
        gen_kw["stopping_criteria"] = stop
    _throw_if_interrupted()
    started = time.perf_counter()
    with torch.inference_mode():
        out_ids = model.generate(**gen_kw)
    _throw_if_interrupted()
    ids_list = out_ids[0, input_len:].detach().cpu().tolist()
    elapsed = max(0.001, time.perf_counter() - started)
    logger.info(
        "SmartLLM: generated %d token(s) in %.2fs (%.2f tokens/s).",
        len(ids_list),
        elapsed,
        len(ids_list) / elapsed,
    )
    if int(max_tokens) > 0 and len(ids_list) >= int(max_tokens):
        logger.warning(
            "SmartLLM: generation reached max_new_tokens=%d. The response may be truncated; "
            "if it contains reasoning but no final answer, keep enable_thinking OFF.",
            int(max_tokens),
        )
    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        raise RuntimeError("SmartLLM: processor has no tokenizer attribute.")
    return tok.decode(ids_list, skip_special_tokens=True)


class SmartLLM:
    """Run a local Hugging Face model or an OpenAI-compatible multimodal API."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_folder": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Path to a full HF model folder (config.json, tokenizer, *.safetensors).",
                    },
                ),
                "backend": (["Local model", "API"], {"default": "Local model"}),
                "api_url": ("STRING", {"default": "http://localhost:8888/v1", "tooltip": "OpenAI-compatible server base URL."}),
                "api_model": (["(Auto)"], {"default": "(Auto)", "tooltip": "Fetch API models to populate this list. Auto selects the server's only available model."}),
                "api_key": ("STRING", {"default": "", "tooltip": "Bearer key, or env:VARIABLE to read it from the ComfyUI server environment."}),
                "prompt_folder": ("STRING", {"default": "", "tooltip": "Folder containing optional UTF-8 Markdown prompt files."}),
                "prompt_file": (["None"], {"default": "None", "tooltip": "Selected Markdown is appended to system_prompt."}),
                "system_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional system message.",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 512,
                        "min": 0,
                        "max": 2147483647,
                        "step": 1,
                        "tooltip": "Maximum new tokens; 0 removes the node-imposed limit. Model/server limits still apply.",
                    },
                ),
                "attn_implementation": (
                    ["sdpa", "eager", "flash_attention_2"],
                    {
                        "default": "sdpa",
                        "tooltip": (
                            "Hugging Face attention backend. flash_attention_2 needs flash-attn + CUDA "
                            "(falls back if missing). Not ComfyUI Sage Attention."
                        ),
                    },
                ),
                "unload_model": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "Unload ON",
                        "label_off": "Unload OFF",
                        "tooltip": "Unload after this node finishes. API mode requires Unsloth model-control access and verifies the model is no longer resident.",
                    },
                ),
                "device_placement": (
                    ["cuda", "auto"],
                    {
                        "default": "cuda",
                        "tooltip": (
                            "cuda forces the complete HF model onto GPU after freeing Comfy's "
                            "cached models, preventing extremely slow CPU offload. auto permits "
                            "Accelerate to offload layers when VRAM is insufficient."
                        ),
                    },
                ),
                "enable_thinking": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Enable reasoning/thinking in chat templates that support it. Keep OFF "
                            "for direct answers and structured prompts; thinking can consume the "
                            "entire token budget before the answer."
                        ),
                    },
                ),
                "find_replace": ("STRING", {"default": "", "multiline": True,
                    "tooltip": "One {starting words},{replacement text} rule per line. Literal, case-sensitive replacements run in order on the final output. Use {} to delete text."}),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "User prompt / instruction.",
                    },
                ),
            },
            "optional": {
                "enabled": ("BOOLEAN", {"default": True, "label_on": "Enabled", "label_off": "Disabled"}),
                "clear_vram_before_load": CLEAR_VRAM_INPUT,
                "megapixels": MEGAPIXELS_INPUT,
                # Updated by the frontend on re-enable to invalidate older cached generations.
                "generation_revision": ("INT", {"default": 0, "min": 0, "max": 9007199254740991}),
                "image": (
                    "IMAGE",
                    {"tooltip": "Optional. First image (batch index 0) for multimodal chat."},
                ),
                "image_2": (
                    "IMAGE",
                    {"tooltip": "Optional. Second image (batch index 0), after `image` in the prompt."},
                ),
                "video": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional video IMAGE batch. Every frame is kept in input order. "
                            "IMAGE batches carry no source FPS metadata."
                        ),
                    },
                ),
                "audio": ("AUDIO", {"tooltip": "Optional standard ComfyUI audio; the selected model/server must support audio input."}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, prompt_file, api_model="(Auto)"):
        # Per-node choices are discovered by the shared UI; execution validates paths.
        return True

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    OUTPUT_NODE = False
    CATEGORY = "slikvik/LLM"
    DISPLAY_NAME = "Smart LLM"
    DESCRIPTION = (
        "Run a local Hugging Face model or OpenAI-compatible API with optional "
        "image, video and audio references, Markdown guidance and final text replacements."
    )

    @classmethod
    def IS_CHANGED(
        cls,
        model_folder: str,
        system_prompt: str,
        prompt: str,
        max_tokens: int,
        attn_implementation: str,
        device_placement: str,
        enable_thinking: bool,
        unload_model: bool,
        image: torch.Tensor | None = None,
        image_2: torch.Tensor | None = None,
        video: torch.Tensor | None = None,
        audio: dict[str, Any] | None = None,
        backend: str = "Local model",
        api_url: str = "http://localhost:8888/v1",
        api_model: str = "",
        api_key: str = "",
        prompt_folder: str = "",
        prompt_file: str = "None",
        find_replace: str = "",
        enabled: bool = True,
        generation_revision: int = 0,
        clear_vram_before_load: bool = False,
        megapixels: float = DEFAULT_MEGAPIXELS,
    ):
        if not enabled:
            return "disabled"
        return (
            generation_revision,
            megapixels,
            clear_vram_before_load,
            model_folder,
            system_prompt,
            prompt,
            max_tokens,
            attn_implementation,
            device_placement,
            bool(enable_thinking),
            unload_model,
            backend, api_url, api_model, api_key, prompt_folder, prompt_file, find_replace,
            hashlib.sha256(read_prompt_file(prompt_folder, prompt_file).encode("utf-8")).hexdigest(),
            _audio_cache_key(audio),
            _image_tensor_cache_key(image),
            _image_tensor_cache_key(image_2),
            _image_tensor_cache_key(video),
        )

    def run(
        self,
        model_folder: str,
        system_prompt: str,
        prompt: str,
        max_tokens: int,
        attn_implementation: str,
        device_placement: str,
        enable_thinking: bool,
        unload_model: bool,
        image: torch.Tensor | None = None,
        image_2: torch.Tensor | None = None,
        video: torch.Tensor | None = None,
        audio: dict[str, Any] | None = None,
        backend: str = "Local model",
        api_url: str = "http://localhost:8888/v1",
        api_model: str = "",
        api_key: str = "",
        prompt_folder: str = "",
        prompt_file: str = "None",
        find_replace: str = "",
        enabled: bool = True,
        generation_revision: int = 0,
        clear_vram_before_load: bool = False,
        megapixels: float = DEFAULT_MEGAPIXELS,
    ):
        if not enabled:
            return (None,)
        replacement_pairs = parse_output_replacements(find_replace, "SmartLLM")
        if int(max_tokens) < 0:
            raise ValueError("SmartLLM: max_tokens must be zero or positive.")
        extra_prompt = read_prompt_file(prompt_folder, prompt_file)
        combined_system = system_prompt
        if extra_prompt:
            combined_system += f"\n\nSELECTED MARKDOWN GUIDANCE ({prompt_file})\n{extra_prompt}"
        _throw_if_interrupted()

        pil_images: list[Any] = []
        if image is not None:
            pil_images.append(_comfy_image_to_pil(image, megapixels))
        if image_2 is not None:
            pil_images.append(_comfy_image_to_pil(image_2, megapixels))

        pil_video: list[Any] | None = None
        if video is not None:
            if video.ndim == 4:
                logger.info(
                    "SmartLLM: video batch shape=%s (frames=%d). Preparing frames…",
                    tuple(video.shape),
                    int(video.shape[0]),
                )
            pil_video = _comfy_batch_to_pils(video, int(video.shape[0]), megapixels)

        waveform, _ = _prepare_comfy_audio(audio)
        cache_key = None
        _throw_if_interrupted()
        if backend == "API":
            if clear_vram_before_load:
                _release_comfy_vram()
            root, remote_model = h3_api.resolve_model(api_url, api_key, "" if api_model == "(Auto)" else api_model)
        elif backend == "Local model":
            resolved = _validate_model_folder(model_folder)
            attn_norm = _normalize_attn(attn_implementation)
            placement = _normalize_device_placement(device_placement)
            cache_key = (resolved, attn_norm, placement)
            model, processor = _load_model(resolved, attn_norm, placement, clear_vram_before_load=clear_vram_before_load)
        else:
            raise ValueError("SmartLLM: unknown backend.")
        try:
            _throw_if_interrupted()
            kwargs = dict(system_prompt=combined_system, user_prompt=prompt,
                          max_tokens=int(max_tokens), pil_images=pil_images, pil_video=pil_video,
                          video_fps=None, audio_waveform=waveform, enable_thinking=bool(enable_thinking))
            if backend == "API":
                text = h3_api.generate(root, remote_model, api_key, **kwargs)
            else:
                text = _generate_text(model, processor, **kwargs)
            _throw_if_interrupted()
            return (apply_output_replacements(text, replacement_pairs),)
        finally:
            if unload_model:
                if cache_key is not None:
                    _free_cache_entry(cache_key)
                else:
                    failed = sys.exc_info()[0] is not None
                    try:
                        h3_api.unload(root, remote_model, api_key)
                    except Exception:
                        if not failed:
                            raise
                        logger.exception("SmartLLM: API unload also failed during error cleanup.")


NODE_CLASS_MAPPINGS = {
    "SmartLLM": SmartLLM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SmartLLM": "Smart LLM",
}
