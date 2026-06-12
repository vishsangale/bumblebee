"""Stdlib test runner so the suite executes without pytest installed.

    python tests/_runner.py

Supports the pytest fixtures we actually use: ``tmp_path`` (a fresh temp dir per
test) and ``capsys`` (ignored). Under real pytest these same files run normally.
"""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import sys
import tempfile
import traceback

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _load_module(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> int:
    test_files = sorted(p for p in (ROOT / "tests").glob("test_*.py"))
    passed = failed = 0
    failures: list[str] = []

    for path in test_files:
        module = _load_module(path)
        for name, fn in sorted(vars(module).items()):
            if not (name.startswith("test_") and inspect.isfunction(fn)):
                continue
            kwargs = {}
            params = inspect.signature(fn).parameters
            tmp = None
            if "tmp_path" in params:
                tmp = tempfile.TemporaryDirectory()
                kwargs["tmp_path"] = pathlib.Path(tmp.name)
            if "capsys" in params:
                kwargs["capsys"] = None
            try:
                fn(**kwargs)
                passed += 1
            except Exception:  # noqa: BLE001
                failed += 1
                failures.append(f"{path.name}::{name}\n{traceback.format_exc()}")
            finally:
                if tmp is not None:
                    tmp.cleanup()

    print(f"\n{passed} passed, {failed} failed")
    for f in failures:
        print("\nFAILED " + f)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
