"""Built-in model backends.

Importing this package registers every backend. The stdlib backends (oracle,
hashstub) are imported eagerly; the torch-dependent backends register a loader
whose heavy imports only fire when the backend is actually instantiated.
"""

from __future__ import annotations

from . import hashstub, huggingface, local_checkpoint, oracle  # noqa: F401

__all__ = ["oracle", "hashstub", "huggingface", "local_checkpoint"]
