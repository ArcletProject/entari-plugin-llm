import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from arclet.entari import local_data


def _data_path(filename: str) -> Path:
    return local_data.get_data_file("entari_plugin_llm", filename)


def load_json(filename: str) -> dict[str, Any]:
    """Read a plugin JSON object, returning an empty dict for missing or invalid data."""
    try:
        data = json.loads(_data_path(filename).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_json(filename: str, data: dict[str, Any]) -> None:
    """Atomically replace a plugin JSON file, letting the caller handle write errors."""
    path = _data_path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, indent=2)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
