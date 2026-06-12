"""CLI smoke tests."""

from __future__ import annotations

from litebench.cli import main
from litebench.core.model import parse_model_spec


def test_parse_model_spec():
    assert parse_model_spec("oracle") == {"backend": "oracle"}
    assert parse_model_spec("hashstub:seed=3") == {"backend": "hashstub", "seed": 3}
    spec = parse_model_spec("hf:model_id=gpt2,dtype=float16")
    assert spec == {"backend": "hf", "model_id": "gpt2", "dtype": "float16"}


def test_cli_run_and_compare(tmp_path, capsys=None):
    rc = main(["run", "--model", "oracle", "--suite", "generative_core",
               "--fidelity", "proxy", "--no-cache", "--out", str(tmp_path / "a")])
    assert rc == 0
    rc = main(["run", "--model", "hashstub:seed=0", "--suite", "generative_core",
               "--fidelity", "proxy", "--no-cache", "--out", str(tmp_path / "b")])
    assert rc == 0
    rc = main(["compare", str(tmp_path / "a"), str(tmp_path / "b")])
    assert rc == 0


def test_cli_list():
    assert main(["list"]) == 0
