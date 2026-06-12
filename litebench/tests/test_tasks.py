"""Task-level tests: determinism, capabilities, and oracle scoring."""

from __future__ import annotations

from litebench.core.fidelity import PROXY
from litebench.core.task import get_task, list_tasks
from litebench.models.oracle import OracleModel


def test_all_builtin_tasks_registered():
    assert set(list_tasks()) >= {"mqar", "needle", "synthetic_mc", "perplexity"}


def test_tasks_build_deterministically():
    for slug in ("mqar", "needle", "synthetic_mc", "perplexity"):
        task = get_task(slug)
        a = task.build(n=3, seed=0, fidelity=PROXY)
        b = task.build(n=3, seed=0, fidelity=PROXY)
        assert [e.uid for e in a] == [e.uid for e in b]
        assert [e.input for e in a] == [e.input for e in b]
        # uids are unique within a build
        assert len({e.uid for e in a}) == len(a)


def test_oracle_scores_generative_and_mc_perfectly():
    model = OracleModel()
    for slug in ("mqar", "needle", "synthetic_mc"):
        task = get_task(slug)
        for ex in task.build(n=4, seed=1, fidelity=PROXY):
            pred = task.evaluate(model, ex)
            assert pred.correct is True, f"{slug} oracle should be correct: {ex.uid}"
            assert pred.score == 1.0


def test_intrinsic_metric_is_nll():
    task = get_task("perplexity")
    model = OracleModel()
    ex = task.build(n=1, seed=0, fidelity=PROXY)[0]
    pred = task.evaluate(model, ex)
    assert pred.metric == "nll"
    assert pred.score >= 0.0
