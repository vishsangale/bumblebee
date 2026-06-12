"""Paired-bootstrap comparison. Pure stdlib (no numpy).

Two numbers in a table is not a result; a confidence interval that excludes zero
is. Given per-example scores from two runs (already paired by uid), report the
mean difference, a bootstrap CI, a two-sided p-value, and a verdict.
"""

from __future__ import annotations

import random
from typing import Any, Sequence


def paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compare ``a`` against ``b`` on paired per-example scores.

    Returns mean_diff (a - b), CI bounds, p_value, and verdict. ``verdict`` is
    framed from a's perspective: "win" if a is reliably better than b.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("paired_bootstrap requires equal-length, aligned score vectors")
    n = len(scores_a)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "verdict": "tie"}

    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    mean_diff = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()

    lo_idx = int((alpha / 2) * n_resamples)
    hi_idx = min(int((1 - alpha / 2) * n_resamples), n_resamples - 1)
    ci_low, ci_high = boot_means[lo_idx], boot_means[hi_idx]

    # two-sided p-value: how often the resampled mean crosses zero
    n_le = sum(1 for m in boot_means if m <= 0.0)
    n_ge = sum(1 for m in boot_means if m >= 0.0)
    p_value = min(1.0, 2.0 * min(n_le, n_ge) / n_resamples)

    if ci_low > 0.0:
        verdict = "win" if higher_is_better else "loss"
    elif ci_high < 0.0:
        verdict = "loss" if higher_is_better else "win"
    else:
        verdict = "tie"

    return {
        "n": n,
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "verdict": verdict,
    }
