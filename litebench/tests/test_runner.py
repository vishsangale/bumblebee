"""End-to-end runner + artifacts + cache tests."""

from __future__ import annotations

import json

from litebench.core.cache import LocalFileCache, NullCache
from litebench.core.report import load_summary, write_artifacts
from litebench.core.runner import run_suite
from litebench.models.hashstub import HashStubModel
from litebench.models.oracle import OracleModel


def test_oracle_perfect_on_accuracy_suite():
    summary = run_suite(OracleModel(), "generative_core", "proxy", cache=NullCache())
    assert summary.overall["mean_accuracy"] == 1.0
    assert summary.predictions
    assert {t.task for t in summary.tasks} == {"mqar", "needle"}


def test_capability_error_for_missing_capability(tmp_path=None):
    # OracleModel supports everything; build a crippled model that supports nothing.
    class Crippled(OracleModel):
        capabilities = ()

    try:
        run_suite(Crippled(), "generative_core", "proxy", cache=NullCache())
    except ValueError as exc:
        assert "capability" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing capability")


def test_cache_hit_skips_model(tmp_path):
    cache = LocalFileCache(tmp_path / "cache")
    summary1 = run_suite(HashStubModel(seed=0), "all", "proxy", cache=cache)

    # A model that explodes if called proves the second run is a pure cache hit.
    class Exploding(HashStubModel):
        def generate(self, *a, **k):
            raise AssertionError("cache miss: model was called")

        def loglikelihood(self, *a, **k):
            raise AssertionError("cache miss: model was called")

        def token_nll(self, *a, **k):
            raise AssertionError("cache miss: model was called")

    exploding = Exploding(seed=0)
    summary2 = run_suite(exploding, "all", "proxy", cache=cache)
    assert summary1.cache_key == summary2.cache_key
    assert summary1.overall == summary2.overall


def test_artifacts_roundtrip(tmp_path):
    summary = run_suite(HashStubModel(seed=2), "all", "smoke", cache=NullCache())
    paths = write_artifacts(tmp_path / "run", summary)
    assert paths["summary"].exists() and paths["predictions"].exists()

    # summary.json is prediction-free; predictions live in the jsonl
    with paths["summary"].open() as fh:
        on_disk = json.load(fh)
    assert "predictions" not in on_disk

    reloaded = load_summary(tmp_path / "run")
    assert reloaded.cache_key == summary.cache_key
    assert len(reloaded.predictions) == len(summary.predictions)
