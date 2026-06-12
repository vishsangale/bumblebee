"""Built-in tasks. Importing this package registers every task slug."""

from __future__ import annotations

from .generative import mqar, needle  # noqa: F401
from .intrinsic import perplexity  # noqa: F401
from .mc import synthetic_mc  # noqa: F401

__all__ = ["mqar", "needle", "synthetic_mc", "perplexity"]
