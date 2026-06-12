"""Plain data records passed between tasks, models, the runner, and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Example:
    """One scored item. ``uid`` is stable across runs (tasks build from seed),
    which is what lets two runs be paired for statistical comparison."""

    task: str
    uid: str
    input: str
    target: str
    length: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Prediction:
    uid: str
    task: str
    length: int
    metric: str  # "accuracy" | "nll"
    score: float  # accuracy in {0.0, 1.0}; nll >= 0.0 (per-token)
    output: str
    correct: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "task": self.task,
            "length": self.length,
            "metric": self.metric,
            "score": self.score,
            "output": self.output,
            "correct": self.correct,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Prediction":
        return cls(
            uid=d["uid"],
            task=d["task"],
            length=d["length"],
            metric=d["metric"],
            score=d["score"],
            output=d["output"],
            correct=d.get("correct"),
            extra=d.get("extra", {}),
        )


@dataclass
class TaskResult:
    task: str
    metric: str
    n: int
    value: float  # accuracy mean, or perplexity for nll tasks
    by_length: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "metric": self.metric,
            "n": self.n,
            "value": self.value,
            "by_length": {str(k): v for k, v in self.by_length.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskResult":
        return cls(
            task=d["task"],
            metric=d["metric"],
            n=d["n"],
            value=d["value"],
            by_length={int(k): v for k, v in d.get("by_length", {}).items()},
        )


@dataclass
class RunSummary:
    model: str
    model_fingerprint: str
    suite: str
    fidelity: str
    tasks: list[TaskResult]
    overall: dict[str, Any]
    cache_key: str
    predictions: list[Prediction] = field(default_factory=list)

    def to_dict(self, *, include_predictions: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "model": self.model,
            "model_fingerprint": self.model_fingerprint,
            "suite": self.suite,
            "fidelity": self.fidelity,
            "tasks": [t.to_dict() for t in self.tasks],
            "overall": self.overall,
            "cache_key": self.cache_key,
        }
        if include_predictions:
            d["predictions"] = [p.to_dict() for p in self.predictions]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunSummary":
        return cls(
            model=d["model"],
            model_fingerprint=d["model_fingerprint"],
            suite=d["suite"],
            fidelity=d["fidelity"],
            tasks=[TaskResult.from_dict(t) for t in d["tasks"]],
            overall=d["overall"],
            cache_key=d["cache_key"],
            predictions=[Prediction.from_dict(p) for p in d.get("predictions", [])],
        )
