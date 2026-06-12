"""Shared deterministic text helpers for procedural tasks."""

from __future__ import annotations

import random

# A small closed vocabulary keeps generated contexts readable and reproducible.
FILLER_WORDS = (
    "the quick brown fox jumps over a lazy dog while distant bells ring softly "
    "across the quiet valley as morning light spreads through tall grass and "
    "rivers wind past old stone bridges toward the patient sea"
).split()


def filler(rng: random.Random, n_words: int) -> str:
    """A run of ``n_words`` plausible filler words."""
    if n_words <= 0:
        return ""
    return " ".join(rng.choice(FILLER_WORDS) for _ in range(n_words))


def seeded_rng(*parts: object) -> random.Random:
    """Deterministic RNG keyed on the given parts (so uids are stable)."""
    return random.Random("\x1f".join(str(p) for p in parts))
