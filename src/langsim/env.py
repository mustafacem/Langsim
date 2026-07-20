"""Safe, intentionally narrow loading of local runtime settings."""

from __future__ import annotations

import os
from pathlib import Path


_ALLOWED_KEYS = frozenset({"OPENROUTER_API_KEY", "OPENROUTER_MODEL"})


def load_project_env(path: Path | str = ".env") -> None:
    """Load unset OpenRouter settings from a conventional `.env` file.

    The file is parsed as data, never sourced as a shell script. This keeps a
    project-local API key convenient without making arbitrary `.env` content
    executable. Existing process environment variables always win.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped.removeprefix("export ").lstrip()
        key, separator, value = stripped.partition("=")
        key = key.strip()
        if not separator or key not in _ALLOWED_KEYS or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if value:
            os.environ[key] = value

