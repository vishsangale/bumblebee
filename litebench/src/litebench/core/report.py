"""Artifacts (summary.json + predictions.jsonl) and run comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .stats import paired_bootstrap
from .types import Prediction, RunSummary


def write_artifacts(write_dir: str | Path, summary: RunSummary) -> dict[str, Path]:
    out = Path(write_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    preds_path = out / "predictions.jsonl"

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary.to_dict(include_predictions=False), fh, indent=2, sort_keys=True)

    with preds_path.open("w", encoding="utf-8") as fh:
        for p in summary.predictions:
            fh.write(json.dumps(p.to_dict()) + "\n")

    return {"summary": summary_path, "predictions": preds_path}


def load_summary(path: str | Path) -> RunSummary:
    """Load a run from its directory or a summary.json path, rehydrating
    predictions from the sibling predictions.jsonl when present."""
    p = Path(path)
    summary_path = p / "summary.json" if p.is_dir() else p
    with summary_path.open("r", encoding="utf-8") as fh:
        summary = RunSummary.from_dict(json.load(fh))

    preds_path = summary_path.parent / "predictions.jsonl"
    if not summary.predictions and preds_path.exists():
        with preds_path.open("r", encoding="utf-8") as fh:
            summary.predictions = [Prediction.from_dict(json.loads(line)) for line in fh if line.strip()]
    return summary


def compare(run_a: RunSummary, run_b: RunSummary, *, seed: int = 0) -> dict[str, Any]:
    """Pair predictions by (task, uid) and report per-task + overall verdicts.

    For accuracy tasks higher is better; for nll tasks lower is better.
    """
    a_by_key = {(p.task, p.uid): p for p in run_a.predictions}
    b_by_key = {(p.task, p.uid): p for p in run_b.predictions}
    shared = sorted(a_by_key.keys() & b_by_key.keys())
    if not shared:
        raise ValueError(
            "no shared predictions to compare; runs must use the same suite, "
            "fidelity, and task versions, and carry predictions"
        )

    tasks = sorted({task for task, _ in shared})
    per_task: dict[str, Any] = {}
    pooled_a: list[float] = []
    pooled_b: list[float] = []
    pooled_higher = True

    for task in tasks:
        keys = [k for k in shared if k[0] == task]
        sa = [a_by_key[k].score for k in keys]
        sb = [b_by_key[k].score for k in keys]
        metric = a_by_key[keys[0]].metric
        higher = metric != "nll"
        per_task[task] = {
            "metric": metric,
            **paired_bootstrap(sa, sb, seed=seed, higher_is_better=higher),
        }
        pooled_a.extend(sa)
        pooled_b.extend(sb)
        pooled_higher = higher  # mixed-metric pools are reported per task anyway

    overall = paired_bootstrap(pooled_a, pooled_b, seed=seed, higher_is_better=pooled_higher)
    return {
        "model_a": run_a.model,
        "model_b": run_b.model,
        "suite": run_a.suite,
        "fidelity": run_a.fidelity,
        "per_task": per_task,
        "overall": overall,
    }
