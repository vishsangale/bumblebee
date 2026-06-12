"""Content-addressed run cache. A repeat run is a free dict load."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def cache_key(model_fingerprint: str, suite: str, fidelity: str, *, extra: str = "") -> str:
    raw = "\x1f".join([model_fingerprint, suite, fidelity, extra])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class LocalFileCache:
    """Stores run summaries as JSON under a root dir (default ~/.litebench/cache)."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        if root is None:
            root = os.environ.get("LITEBENCH_CACHE", Path.home() / ".litebench" / "cache")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def put(self, key: str, payload: dict[str, Any]) -> None:
        tmp = self._path(key).with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        tmp.replace(self._path(key))


class NullCache:
    """Disables caching (always miss, never store)."""

    def get(self, key: str) -> dict[str, Any] | None:
        return None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        return None
