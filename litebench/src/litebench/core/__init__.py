"""litebench core: stdlib-only harness primitives."""

from __future__ import annotations

from .cache import LocalFileCache, NullCache, cache_key
from .fidelity import FIDELITIES, Fidelity, get_fidelity
from .model import (
    LogLikelihood,
    Model,
    Response,
    TokenNLL,
    load_model,
    parse_model_spec,
    register_backend,
)
from .report import compare, load_summary, write_artifacts
from .runner import run_suite
from .stats import paired_bootstrap
from .suite import get_suite, list_suites, register_suite
from .task import (
    GenerativeTask,
    IntrinsicTask,
    MultipleChoiceTask,
    Task,
    get_task,
    list_tasks,
    normalize_answer,
    register_task,
)
from .types import Example, Prediction, RunSummary, TaskResult

__all__ = [
    "Fidelity",
    "FIDELITIES",
    "get_fidelity",
    "Model",
    "Response",
    "LogLikelihood",
    "TokenNLL",
    "load_model",
    "parse_model_spec",
    "register_backend",
    "Task",
    "GenerativeTask",
    "MultipleChoiceTask",
    "IntrinsicTask",
    "register_task",
    "get_task",
    "list_tasks",
    "normalize_answer",
    "get_suite",
    "list_suites",
    "register_suite",
    "run_suite",
    "paired_bootstrap",
    "compare",
    "load_summary",
    "write_artifacts",
    "LocalFileCache",
    "NullCache",
    "cache_key",
    "Example",
    "Prediction",
    "TaskResult",
    "RunSummary",
]
