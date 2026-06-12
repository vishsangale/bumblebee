"""Bridge to EleutherAI's lm-evaluation-harness.

Exposes a standard lm-eval task (hellaswag, piqa, arc_easy, ...) as a litebench
``MultipleChoiceTask`` so it runs through the same runner/cache/compare path as
the built-in tasks. lm-eval is imported lazily; install with
``pip install litebench[lm-eval]``.

Usage::

    from litebench.bridges.lm_eval import register_lm_eval_task
    register_lm_eval_task("hellaswag")          # adds slug "lm_eval:hellaswag"
    run_suite(model, suite="lm_eval:hellaswag", fidelity="smoke")
"""

from __future__ import annotations

from ..core.fidelity import Fidelity
from ..core.suite import register_suite
from ..core.task import MultipleChoiceTask, register_task
from ..core.types import Example


def _load_lm_eval_docs(task_name: str):
    # Lazy: only import lm_eval when a bridged task is actually built.
    from lm_eval.tasks import get_task_dict  # type: ignore

    task_obj = get_task_dict([task_name])[task_name]
    if task_obj.has_test_docs():
        docs = list(task_obj.test_docs())
    elif task_obj.has_validation_docs():
        docs = list(task_obj.validation_docs())
    else:
        docs = list(task_obj.training_docs())
    return task_obj, docs


def register_lm_eval_task(task_name: str) -> str:
    """Register an lm-eval task under the slug ``lm_eval:<task_name>`` and a
    single-task suite of the same name. Returns the slug."""
    slug = f"lm_eval:{task_name}"

    @register_task
    class _BridgedTask(MultipleChoiceTask):
        pass

    _BridgedTask.slug = slug

    def build(self, *, n: int, seed: int, fidelity: Fidelity, _name: str = task_name) -> list[Example]:
        task_obj, docs = _load_lm_eval_docs(_name)
        examples: list[Example] = []
        for i, doc in enumerate(docs[:n]):
            choices = task_obj.doc_to_choice(doc) if hasattr(task_obj, "doc_to_choice") else doc["choices"]["text"]
            gold_idx = task_obj.doc_to_target(doc)
            target = choices[int(gold_idx)] if isinstance(gold_idx, int) else str(gold_idx)
            context = task_obj.doc_to_text(doc)
            examples.append(
                Example(
                    task=slug,
                    uid=f"{slug}-{i}",
                    input=context,
                    target=target,
                    length=len(context.split()),
                    meta={"choices": list(choices)},
                )
            )
        return examples

    _BridgedTask.build = build  # type: ignore[assignment]
    register_suite(slug, [slug])
    return slug
