"""Remember what the model learned about images.

Platform image URLs (notably QQ) expire, so the URL itself is useless after a
while. If the model has already described an image, keep that description
around and reuse it when the image is stripped from the history.
"""

from __future__ import annotations

from contextlib import suppress
from functools import cache

from ._jsondata import load_json, save_json

_IMAGE_FILE = "image_descriptions.json"
_MAX_ENTRIES = 500
_MAX_URL_LENGTH = 2048


@cache
def _load() -> dict[str, str]:
    images = load_json(_IMAGE_FILE).get("images")
    if not isinstance(images, dict):
        return {}
    return {key: value for key, value in images.items() if isinstance(value, str)}


def reset_cache() -> None:
    """Drop the in-process cache (mainly useful for tests)."""
    _load.cache_clear()


def remember_image(url: str | None, description: str | None) -> None:
    """Store a model-generated description for an image URL."""
    if not url or not description or url.startswith("data:") or len(url) > _MAX_URL_LENGTH:
        return

    text = " ".join(description.split())
    if not text:
        return

    cache = _load()
    cache.pop(url, None)
    cache[url] = text
    while len(cache) > _MAX_ENTRIES:
        cache.pop(next(iter(cache)), None)

    with suppress(OSError, ValueError):
        save_json(_IMAGE_FILE, {"version": 1, "images": cache})


def image_description(url: str | None) -> str | None:
    """Return the remembered description for an image URL, if any."""
    if not url:
        return None
    return _load().get(url)
