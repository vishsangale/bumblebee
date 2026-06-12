"""Task protocol, the three task families, and the task registry.

A task owns its model-call pattern so the runner stays generic. Tasks must build
deterministically from ``(seed, fidelity)`` so example uids align across runs.
"""

from __future__ import annotations

import re
from typing import Iterable

from .fidelity import Fidelity
from .model import Model
from .types import Example, Prediction

# --- scoring helpers --------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, drop punctuation/articles, squash
    whitespace. Keeps generative exact-match forgiving but deterministic."""
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    text = _ARTICLES.sub(" ", text)
    return _WS.sub(" ", text).strip()


# --- task base + families ---------------------------------------------------


class Task:
    slug: str = "base"
    family: str = "generative"
    required_capability: str = "generate"

    def build(self, *, n: int, seed: int, fidelity: Fidelity) -> list[Example]:
        raise NotImplementedError

    def evaluate(self, model: Model, example: Example) -> Prediction:
        raise NotImplementedError


class GenerativeTask(Task):
    """Free-form generation scored by normalized match. ``match_mode`` is
    "exact" (default) or "contains" (target appears in the output)."""

    family = "generative"
    required_capability = "generate"
    match_mode = "exact"

    def evaluate(self, model: Model, example: Example) -> Prediction:
        max_new = int(example.meta.get("max_new_tokens", 16))
        resp = model.generate(example.input, max_new_tokens=max_new, gold=example.target)
        pred = normalize_answer(resp.text)
        target = normalize_answer(example.target)
        if self.match_mode == "contains":
            correct = bool(target) and target in pred
        else:
            correct = pred == target
        return Prediction(
            uid=example.uid,
            task=example.task,
            length=example.length,
            metric="accuracy",
            score=1.0 if correct else 0.0,
            output=resp.text,
            correct=correct,
            extra={"output_tokens": resp.output_tokens},
        )


class MultipleChoiceTask(Task):
    """Pick the choice with the highest length-normalized log-likelihood.

    Examples must carry ``meta["choices"]`` (list[str]); ``target`` is the text
    of the correct choice.
    """

    family = "multiple_choice"
    required_capability = "loglikelihood"

    def evaluate(self, model: Model, example: Example) -> Prediction:
        choices: list[str] = list(example.meta["choices"])
        scores = []
        for choice in choices:
            ll = model.loglikelihood(example.input, choice, gold=example.target)
            # length-normalize so longer choices are not penalized
            scores.append(ll.logprob / max(len(choice), 1))
        best = max(range(len(choices)), key=lambda i: scores[i])
        chosen = choices[best]
        correct = normalize_answer(chosen) == normalize_answer(example.target)
        return Prediction(
            uid=example.uid,
            task=example.task,
            length=example.length,
            metric="accuracy",
            score=1.0 if correct else 0.0,
            output=chosen,
            correct=correct,
            extra={"choice_scores": scores},
        )


class IntrinsicTask(Task):
    """Per-token negative log-likelihood over a text. Aggregated as perplexity."""

    family = "intrinsic"
    required_capability = "nll"

    def evaluate(self, model: Model, example: Example) -> Prediction:
        result = model.token_nll(example.input, gold=example.target)
        per_token = result.sum_nll / max(result.n_tokens, 1)
        return Prediction(
            uid=example.uid,
            task=example.task,
            length=example.length,
            metric="nll",
            score=per_token,
            output="",
            correct=None,
            extra={"n_tokens": result.n_tokens},
        )


# --- registry ---------------------------------------------------------------

_TASKS: dict[str, Task] = {}


def register_task(cls: type[Task]) -> type[Task]:
    instance = cls()
    _TASKS[instance.slug] = instance
    return cls


def get_task(slug: str) -> Task:
    import litebench.tasks  # noqa: F401  (registers built-in tasks)

    try:
        return _TASKS[slug]
    except KeyError:
        raise ValueError(f"unknown task {slug!r}; registered: {sorted(_TASKS)}") from None


def list_tasks() -> list[str]:
    import litebench.tasks  # noqa: F401

    return sorted(_TASKS)


def iter_registered() -> Iterable[Task]:
    import litebench.tasks  # noqa: F401

    return list(_TASKS.values())
