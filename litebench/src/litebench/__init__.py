"""litebench — a cheap, dependency-light eval harness for small LLMs.

Quickstart::

    from litebench import load_model, run_suite
    model = load_model({"backend": "hashstub"})
    summary = run_suite(model, "generative_core", "proxy")
    print(summary.overall)
"""

from __future__ import annotations

from .core import (  # noqa: F401
    Example,
    Fidelity,
    GenerativeTask,
    IntrinsicTask,
    LocalFileCache,
    Model,
    MultipleChoiceTask,
    Prediction,
    RunSummary,
    Task,
    compare,
    get_suite,
    get_task,
    list_suites,
    list_tasks,
    load_model,
    load_summary,
    paired_bootstrap,
    parse_model_spec,
    register_backend,
    register_suite,
    register_task,
    run_suite,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "load_model",
    "run_suite",
    "compare",
    "load_summary",
    "parse_model_spec",
    "register_backend",
    "register_task",
    "register_suite",
    "get_task",
    "get_suite",
    "list_tasks",
    "list_suites",
    "paired_bootstrap",
    "Model",
    "Task",
    "GenerativeTask",
    "MultipleChoiceTask",
    "IntrinsicTask",
    "Fidelity",
    "Example",
    "Prediction",
    "RunSummary",
    "LocalFileCache",
]
