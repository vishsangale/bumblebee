"""Statistics + comparison tests."""

from __future__ import annotations

from litebench.core.cache import NullCache
from litebench.core.report import compare
from litebench.core.runner import run_suite
from litebench.core.stats import paired_bootstrap
from litebench.models.hashstub import HashStubModel
from litebench.models.oracle import OracleModel


def test_bootstrap_detects_clear_win():
    a = [1.0] * 40
    b = [0.0] * 40
    r = paired_bootstrap(a, b, seed=0)
    assert r["verdict"] == "win"
    assert r["ci_low"] > 0.0
    assert abs(r["mean_diff"] - 1.0) < 1e-9


def test_bootstrap_ties_on_identical():
    a = [1.0, 0.0, 1.0, 0.0] * 10
    r = paired_bootstrap(a, list(a), seed=0)
    assert r["verdict"] == "tie"
    assert r["mean_diff"] == 0.0


def test_bootstrap_lower_is_better_flips_verdict():
    # a has lower (better) nll than b
    a = [1.0] * 30
    b = [3.0] * 30
    r = paired_bootstrap(a, b, seed=0, higher_is_better=False)
    assert r["verdict"] == "win"


def test_compare_oracle_beats_stub_on_accuracy():
    oracle = run_suite(OracleModel(), "generative_core", "smoke", cache=NullCache())
    stub = run_suite(HashStubModel(seed=0), "generative_core", "smoke", cache=NullCache())
    result = compare(oracle, stub)
    assert result["overall"]["verdict"] == "win"
    for task, r in result["per_task"].items():
        assert r["metric"] == "accuracy"
        assert r["mean_diff"] >= 0.0


def test_compare_requires_shared_predictions():
    a = run_suite(HashStubModel(seed=0), "generative_core", "proxy", cache=NullCache())
    b = run_suite(HashStubModel(seed=0), "intrinsic_core", "proxy", cache=NullCache())
    try:
        compare(a, b)
    except ValueError as exc:
        assert "shared" in str(exc)
    else:
        raise AssertionError("expected ValueError for disjoint runs")
