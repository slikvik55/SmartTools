"""Visual style and system prompt configuration for the H3 prompt nodes."""

import json
from pathlib import Path


_STYLES_PATH = Path(__file__).with_name("h3_prompt_config.json")


def _read_config():
    try:
        config = json.loads(_STYLES_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read H3 configuration from {_STYLES_PATH}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"{_STYLES_PATH} must contain a JSON object.")
    return config


def read_visual_styles():
    config = _read_config()
    styles = config.get("visual_styles", config)
    if not isinstance(styles, dict) or "Auto" not in styles or any(
        not name.strip() or not isinstance(text, str) or not text.strip()
        for name, text in styles.items()
    ):
        raise ValueError(f"{_STYLES_PATH} must map style names to nonempty strings and include Auto.")
    return styles


def visual_style_text(name):
    return read_visual_styles().get(name, name)


def read_system_prompts() -> dict[str, str]:
    section = _read_config().get("system_prompts")
    prompts = {}
    for key in ("analysis", "generation", "base", "ref2VA", "repair"):
        value = section.get(key) if isinstance(section, dict) else None
        if isinstance(value, list) and all(isinstance(line, str) for line in value):
            value = "\n".join(value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{_STYLES_PATH}: system_prompts.{key} must contain text or a list of lines.")
        prompts[key] = value
    return prompts
