"""OpenAI-compatible transport shared by Smart LLM and Smart H3 LLM; no local model or SDK required."""
from __future__ import annotations

import base64
import asyncio
import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import wave

import torch


def _api_root(url: str) -> str:
    url = url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("SmartTools LLM: api_url must be an HTTP(S) server URL.")
    if url.endswith("/chat/completions"):
        return url[:-len("/chat/completions")]
    return url if url.endswith("/v1") else url + "/v1"


def _error_detail(error, key: str, payload) -> str:
    """Read just structured API diagnostics, never dump a body or validation input."""
    try:
        body = json.loads(error.read(65536).decode("utf-8"))
    except (ValueError, UnicodeError, OSError):
        return ""

    def messages(value):
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [message for item in value for message in messages(item)]
        if isinstance(value, dict):
            for field in ("error", "detail", "message", "msg"):
                if field in value:
                    return messages(value[field])
        return []

    detail = " ".join(messages(body))
    if key:
        detail = detail.replace(key, "[redacted key]")
    # Some servers echo invalid fields. Remove submitted prompt/media strings.
    def submitted_strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from submitted_strings(item)
        elif isinstance(value, dict):
            for field, item in value.items():
                if field in ("messages", "content", "text", "input_audio", "image_url", "data", "url"):
                    yield from submitted_strings(item)

    for value in submitted_strings(payload or {}):
        if len(value) >= 16:
            detail = detail.replace(value, "[redacted input]")
    detail = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [redacted]", detail)
    detail = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[redacted key]", detail)
    detail = re.sub(r"data:[^\s\"']+", "[redacted media]", detail)
    return " ".join(detail.split())[:2000]


def _request(root, path, key, payload=None, *, timeout=600):
    headers = {"Content-Type": "application/json"}
    if key.startswith("env:"):
        name = key[4:].strip()
        key = os.environ.get(name, "")
        if not key:
            raise ValueError(f"SmartTools LLM: API key environment variable {name!r} is empty.")
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        root + path,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = _error_detail(exc, key, payload)
        raise RuntimeError(
            f"SmartTools LLM: API {path} returned HTTP {exc.code}. "
            + (detail if detail else "The server supplied no structured error detail; check its API monitor.")
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError("SmartTools LLM: API connection failed or timed out. Check the server URL.") from exc
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError("SmartTools LLM: API returned an invalid JSON response.") from exc


def list_models(url: str, key: str) -> list[str]:
    response = _request(_api_root(url), "/models", key, timeout=30)
    if not isinstance(response, dict) or not isinstance(response.get("data"), list):
        raise RuntimeError("SmartTools LLM: API returned an invalid model list.")
    return list(dict.fromkeys(row["id"] for row in response["data"]
                             if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"].strip()))


def _matches_model(requested: str, resident: str) -> bool:
    """Match a public ID or its local owner/model folder, including a GGUF variant."""
    wanted = requested.replace("\\", "/").rstrip("/")
    actual = resident.replace("\\", "/").rstrip("/")
    if wanted.casefold() == actual.casefold():
        return True
    # A bare repository selects its resident variant. Explicit variants must
    # match exactly; never strip a Windows drive colon from a local identifier.
    is_local = wanted.startswith("/") or (len(wanted) > 1 and wanted[1] == ":")
    if not is_local and ":" not in wanted:
        public_base = actual.split(":", 1)[0] if not (len(actual) > 1 and actual[1] == ":") else actual
        return (public_base.casefold() == wanted.casefold()
                or actual.casefold().endswith("/" + wanted.casefold()))
    return False


def _resident_targets(status, requested: str) -> list[str]:
    if not isinstance(status, dict) or not isinstance(status.get("loaded"), list):
        raise RuntimeError("Unsloth returned an invalid model-residency status.")
    targets = []
    serving = status.get("serving", [])
    checkpoints = status.get("serving_checkpoints", [])
    if isinstance(serving, list) and isinstance(checkpoints, list) and len(serving) == len(checkpoints):
        for public, checkpoint in zip(serving, checkpoints):
            if isinstance(public, str) and isinstance(checkpoint, str) and _matches_model(requested, public):
                targets.append(checkpoint)
    identifier = status.get("model_identifier")
    if not targets and isinstance(identifier, str) and _matches_model(requested, identifier):
        targets.append(identifier)
    if not targets:
        targets.extend(item for item in status["loaded"]
                       if isinstance(item, str) and _matches_model(requested, item))
    return list(dict.fromkeys(targets))


def unload(root: str, model: str, key: str) -> None:
    """Unload the named model through Unsloth's management API.

    OpenAI Chat Completions does not define a portable unload operation.
    Preserve any reverse-proxy prefix before /v1 and use the same Bearer key.
    """
    server_root = root.removesuffix("/v1")
    try:
        before = _request(server_root, "/api/inference/status", key, timeout=30)
        targets = _resident_targets(before, model)
        if len(targets) > 1:
            raise RuntimeError("Multiple variants are resident; select the exact model variant before unloading.")
        if not targets:
            if before["loaded"] or before.get("active_model"):
                raise RuntimeError("Cannot map the requested API model to a resident checkpoint; no model was unloaded.")
            return  # Already absent.
        target = targets[0]
        result = _request(server_root, "/api/inference/unload", key,
                          {"model_path": target, "force_cancel_active": False})
        # Unsloth can commit HTTP 200 early and return a deferred failure in JSON.
        if not isinstance(result, dict) or result.get("_deferred_error") or result.get("status") != "unloaded":
            raise RuntimeError("The server did not confirm the model was unloaded.")
        after = _request(server_root, "/api/inference/status", key, timeout=30)
        if (_resident_targets(after, model) or _resident_targets(after, target)
                or after.get("model_identifier") == target):
            raise RuntimeError("Unsloth reported an unload but the selected model is still resident.")
    except RuntimeError as exc:
        raise RuntimeError(
            "SmartTools LLM: API model unload failed. This requires Unsloth's "
            "/api/inference/unload endpoint and model-control permission. "
            "Check the server, or disable unload_model for other API providers. " + str(exc)
        ) from exc


def resolve_model(url: str, key: str, model: str) -> tuple[str, str]:
    root = _api_root(url)
    if not model.strip():
        models = list_models(url, key)
        if len(models) != 1:
            raise ValueError("SmartTools LLM: enter api_model, or load exactly one model on the server.")
        model = models[0]
    return root, model.strip()


def _image_part(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def generate(root, model, key, *, system_prompt, user_prompt, max_tokens,
             pil_images=None, pil_video=None, audio_waveform=None,
             enable_thinking=False, temperature=0.0, **_kwargs):
    content = [_image_part(image) for image in (pil_images or [])]
    if pil_video:
        content.append({"type": "text", "text": (
            f"Video 1 follows as {len(pil_video)} frames in input order. "
            "The source frame rate is unknown; do not infer exact timestamps."
        )})
        content.extend(_image_part(frame) for frame in pil_video)
    if audio_waveform is not None:
        pcm = (audio_waveform.detach().cpu().clamp(-1, 1) * 32767).to(dtype=torch.int16)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(pcm.numpy().astype("<i2").tobytes())
        content.append({"type": "input_audio", "input_audio": {
            "data": base64.b64encode(buffer.getvalue()).decode("ascii"), "format": "wav",
        }})
    content.append({"type": "text", "text": user_prompt})
    payload = {
        "model": model, "stream": False, "temperature": float(temperature),
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": content}],
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if int(max_tokens) > 0:
        payload["max_tokens"] = int(max_tokens)
    response = _request(root, "/chat/completions", key, payload)
    try:
        choice = response["choices"][0]
        text = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("SmartTools LLM: API response did not contain a chat completion.") from exc
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("SmartTools LLM: API returned no final text. Check thinking and model settings.")
    if choice.get("finish_reason") == "length":
        raise RuntimeError("SmartTools LLM: API output was truncated. Increase max_tokens or server context/output limits.")
    return text


try:
    from aiohttp import web
    from server import PromptServer
except ImportError:
    pass
else:
    @PromptServer.instance.routes.post("/smart_tools/h3/api_models")
    async def api_models(request):
        try:
            body = await request.json()
            url, key = body.get("api_url", ""), body.get("api_key", "")
            if not isinstance(url, str) or not isinstance(key, str):
                raise ValueError("SmartTools LLM: API URL and key must be strings.")
            models = await asyncio.to_thread(list_models, url, key)
            return web.json_response({"models": models})
        except (ValueError, RuntimeError, AttributeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
