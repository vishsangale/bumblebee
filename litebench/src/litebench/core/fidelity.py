"""Fidelity tiers: one knob that trades cost for confidence.

Borrowed from orange-palm-tree v2's proxy/smoke/full ladder. ``proxy`` is the
default because the whole point of litebench is cheap tests on small models.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fidelity:
    name: str
    examples_per_task: int
    seeds: tuple[int, ...]
    length_steps: tuple[int, ...]
    max_new_tokens: int


PROXY = Fidelity("proxy", examples_per_task=4, seeds=(0,), length_steps=(128,), max_new_tokens=16)
SMOKE = Fidelity("smoke", examples_per_task=16, seeds=(0, 1, 2), length_steps=(128, 512), max_new_tokens=24)
FULL = Fidelity("full", examples_per_task=64, seeds=(0, 1, 2, 3, 4), length_steps=(512, 2048, 8192), max_new_tokens=32)

FIDELITIES: dict[str, Fidelity] = {f.name: f for f in (PROXY, SMOKE, FULL)}


def get_fidelity(name: str | Fidelity) -> Fidelity:
    if isinstance(name, Fidelity):
        return name
    try:
        return FIDELITIES[name]
    except KeyError:
        raise ValueError(f"unknown fidelity {name!r}; choose from {sorted(FIDELITIES)}") from None
