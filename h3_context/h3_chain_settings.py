"""Project controls and persistent per-clip settings for H3 chains."""

import json
import os
import tempfile
from threading import RLock


from .h3_project_continuation import _project_prefix, _slot_path


_LOCK = RLock()
MAX_SEED = 9007199254740991


def _state_path(project_name):
    return _slot_path(_project_prefix(project_name), 1).parent / "chain_settings.json"


def read_project(project_name):
    path = _state_path(project_name)
    if not path.exists():
        return {"version": 2, "project_name": project_name, "clips": {}}
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("project_name") != project_name or not isinstance(state.get("clips"), dict):
        raise ValueError(f"Invalid chain settings in {path}.")
    return state


def _write_project(project_name, state):
    path = _state_path(project_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, pending = tempfile.mkstemp(prefix=".chain-settings-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False, indent=2)
        os.replace(pending, path)
    finally:
        if os.path.exists(pending):
            os.unlink(pending)


class SmartH3ChainSettings:
    CATEGORY = "slikvik/H3"
    FUNCTION = "resolve"
    RETURN_TYPES = ("BOOLEAN", "STRING", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("run_llm", "project_name", "seed", "clip_index", "context_length", "anchor_clip")
    DESCRIPTION = "Control project, clip, seed, context and anchor. Action buttons request a new generation. Unchanged queues reuse cached results."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "project_name": ("STRING", {"default": "My Project"}),
            "clip_index": ("INT", {"default": 1, "min": 1, "max": 9999}),
            "clip_name": ("STRING", {"default": ""}),
            "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED, "control_after_generate": False}),
            "mode": (["regenerate", "rerun", "continue", "cut"], {"default": "regenerate"}),
            "context_length": ("INT", {"default": 39, "min": 0, "max": 9999}),
            "anchor_clip": ("INT", {"default": 1, "min": 1, "max": 9999}),
            "action_revision": ("INT", {"default": 0, "min": 0, "max": MAX_SEED}),
        }, "optional": {"use_llm": ("BOOLEAN", {"default": True,
            "tooltip": "Off uses the editable Smart LoRA prompt for every action. On allows one LLM prompt per requested action."})}}

    def resolve(self, project_name, clip_index, clip_name, seed, mode,
                context_length=39, anchor_clip=1, action_revision=0, seed_mode=None, use_llm=True):
        _project_prefix(project_name)
        if not 1 <= clip_index <= 9999 or mode not in ("regenerate", "rerun", "continue", "cut"):
            raise ValueError("Choose a valid clip index and chain action.")
        if not 0 <= seed <= MAX_SEED:
            raise ValueError("Choose a valid seed.")
        context = 0 if mode == "cut" or clip_index == 1 else context_length
        if context < 0 or (context and (context < 5 or (context - 5) % 17)):
            raise ValueError("Context must be 0 or an H3 frame count such as 5, 22 or 39.")
        anchor = clip_index if context == 0 else anchor_clip
        if context and not 1 <= anchor < clip_index:
            raise ValueError("The appearance anchor must be an earlier clip in this scene.")
        with _LOCK:
            state = read_project(project_name)
            clip_name = clip_name.strip() or f"Clip {clip_index}"
            settings = dict(project_name=project_name, clip_index=clip_index, clip_name=clip_name,
                            seed=seed, mode=mode, context_length=context, anchor_clip=anchor, use_llm=use_llm)
            previous_seed = state.get("previous_seed")
            if "last_seed" in state and state["last_seed"] != seed:
                previous_seed = state["last_seed"]
            clips = {key: {field: value for field, value in clip.items() if field in settings}
                     for key, clip in state["clips"].items()}
            clips[str(clip_index)] = settings
            state = dict(version=2, project_name=project_name, clips=clips, last_seed=seed,
                         selected_clip=clip_index, continuation_context_length=state.get("continuation_context_length", 39))
            if previous_seed is not None:
                state["previous_seed"] = previous_seed
            if context_length > 0:
                state["continuation_context_length"] = context_length
            _write_project(project_name, state)
        return {"ui": {"controls": [dict(settings, previous_seed=previous_seed)]}, "result": (
            use_llm and mode != "rerun", project_name, seed, clip_index, context, anchor,
        )}


def register_routes():
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/smart_tools/h3_chain_settings")
    async def get_settings(request):
        try:
            with _LOCK:
                state = read_project(request.query.get("project_name", ""))
            return web.json_response(state)
        except (ValueError, OSError) as error:
            return web.json_response({"error": str(error)}, status=400)
