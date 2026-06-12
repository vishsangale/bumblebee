"""Suites: named lists of task slugs."""

from __future__ import annotations

_SUITES: dict[str, list[str]] = {
    "generative_core": ["mqar", "needle"],
    "mc_core": ["synthetic_mc"],
    "intrinsic_core": ["perplexity"],
    "all": ["mqar", "needle", "synthetic_mc", "perplexity"],
}


def register_suite(slug: str, tasks: list[str]) -> None:
    _SUITES[slug] = list(tasks)


def get_suite(slug: str) -> list[str]:
    try:
        return list(_SUITES[slug])
    except KeyError:
        raise ValueError(f"unknown suite {slug!r}; registered: {sorted(_SUITES)}") from None


def list_suites() -> dict[str, list[str]]:
    return {k: list(v) for k, v in _SUITES.items()}
