"""Folder-scoped Markdown selection and ComfyUI discovery route."""
from pathlib import Path


def list_prompt_files(folder: str) -> list[str]:
    if not folder.strip():
        return ["None"]
    path = Path(folder).expanduser().resolve()
    if not path.is_dir():
        raise ValueError("SmartTools LLM: prompt_folder must be an existing directory.")
    return ["None", *sorted((p.name for p in path.iterdir()
                            if p.is_file() and p.suffix.lower() == ".md"), key=str.casefold)]


def read_prompt_file(folder: str, filename: str) -> str:
    if filename == "None" or not filename:
        return ""
    if not folder.strip():
        raise ValueError("SmartTools LLM: set prompt_folder before selecting a Markdown file.")
    root = Path(folder).expanduser().resolve()
    path = (root / filename).resolve()
    if path.parent != root or path.suffix.lower() != ".md":
        raise ValueError("SmartTools LLM: select a Markdown file directly inside prompt_folder.")
    try:
        return path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"SmartTools LLM: cannot read selected Markdown file {filename!r}.") from exc


try:
    from aiohttp import web
    from server import PromptServer
except ImportError:
    pass  # Helpers remain usable outside ComfyUI.
else:
    @PromptServer.instance.routes.get("/smart_tools/h3/prompt_files")
    async def prompt_files(request):
        try:
            return web.json_response({"files": list_prompt_files(request.query.get("folder", ""))})
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
