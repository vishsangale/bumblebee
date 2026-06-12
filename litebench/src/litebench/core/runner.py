"""The runner: iterate a suite against a model, aggregate, cache, emit artifacts."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .cache import LocalFileCache, NullCache, cache_key
from .fidelity import Fidelity, get_fidelity
from .model import Model
from .suite import get_suite
from .task import get_task
from .types import Prediction, RunSummary, TaskResult


def _aggregate(task_slug: str, metric: str, preds: list[Prediction]) -> TaskResult:
    by_length_scores: dict[int, list[float]] = {}
    for p in preds:
        by_length_scores.setdefault(p.length, []).append(p.score)

    if metric == "nll":
        # report perplexity = exp(mean nll); lower is better
        def reduce(scores: list[float]) -> float:
            return math.exp(sum(scores) / len(scores))
    else:
        def reduce(scores: list[float]) -> float:
            return sum(scores) / len(scores)

    by_length = {length: reduce(scores) for length, scores in by_length_scores.items()}
    all_scores = [p.score for p in preds]
    return TaskResult(task=task_slug, metric=metric, n=len(preds), value=reduce(all_scores), by_length=by_length)


def run_suite(
    model: Model,
    suite: str,
    fidelity: str | Fidelity = "proxy",
    *,
    cache: LocalFileCache | NullCache | None = None,
    write_dir: str | Path | None = None,
) -> RunSummary:
    """Run ``suite`` against ``model`` at ``fidelity``.

    On a cache hit the stored summary is returned without touching the model.
    """
    fid = get_fidelity(fidelity)
    if cache is None:
        cache = NullCache()

    key = cache_key(model.fingerprint(), suite, fid.name)
    hit = cache.get(key)
    if hit is not None:
        summary = RunSummary.from_dict(hit)
        if write_dir is not None:
            from .report import write_artifacts

            write_artifacts(write_dir, summary)
        return summary

    task_slugs = get_suite(suite)
    all_preds: list[Prediction] = []
    task_results: list[TaskResult] = []

    for slug in task_slugs:
        task = get_task(slug)
        if not model.supports(task.required_capability):
            raise ValueError(
                f"model {model.name!r} cannot run task {slug!r}: "
                f"needs capability {task.required_capability!r}"
            )
        preds: list[Prediction] = []
        metric = "accuracy"
        for seed in fid.seeds:
            for example in task.build(n=fid.examples_per_task, seed=seed, fidelity=fid):
                pred = task.evaluate(model, example)
                metric = pred.metric
                preds.append(pred)
        all_preds.extend(preds)
        task_results.append(_aggregate(slug, metric, preds))

    overall = _overall(task_results)
    summary = RunSummary(
        model=model.name,
        model_fingerprint=model.fingerprint(),
        suite=suite,
        fidelity=fid.name,
        tasks=task_results,
        overall=overall,
        cache_key=key,
        predictions=all_preds,
    )
    cache.put(key, summary.to_dict())
    if write_dir is not None:
        from .report import write_artifacts

        write_artifacts(write_dir, summary)
    return summary


def _overall(task_results: list[TaskResult]) -> dict[str, Any]:
    acc = [t.value for t in task_results if t.metric == "accuracy"]
    ppl = [t.value for t in task_results if t.metric == "nll"]
    overall: dict[str, Any] = {"n_tasks": len(task_results)}
    if acc:
        overall["mean_accuracy"] = sum(acc) / len(acc)
    if ppl:
        overall["mean_perplexity"] = sum(ppl) / len(ppl)
    return overall
