"""Load version-controlled Markdown prompts packaged with their owning service."""

from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=32)
def load_prompt(package: str, name: str) -> str:
    """Load a required UTF-8 prompt; never silently substitute missing instructions."""
    if not name.endswith(".md") or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError("Prompt name must be a plain Markdown filename")
    text = files(package).joinpath("prompt_templates", name).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty prompt: {package}/{name}")
    return text
