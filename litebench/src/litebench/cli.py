"""litebench command line: run · compare · list."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .core import (
    LocalFileCache,
    NullCache,
    compare,
    list_suites,
    list_tasks,
    load_model,
    load_summary,
    parse_model_spec,
    run_suite,
)
from .core.fidelity import FIDELITIES


def _cmd_run(args: argparse.Namespace) -> int:
    model = load_model(parse_model_spec(args.model))
    cache = NullCache() if args.no_cache else LocalFileCache(args.cache_dir)
    summary = run_suite(model, args.suite, args.fidelity, cache=cache, write_dir=args.out)

    print(f"model    {summary.model}  ({summary.model_fingerprint})")
    print(f"suite    {summary.suite}   fidelity {summary.fidelity}")
    print("-" * 56)
    for t in summary.tasks:
        unit = "ppl" if t.metric == "nll" else "acc"
        print(f"  {t.task:<16} {unit} {t.value:8.4f}   n={t.n}")
    print("-" * 56)
    print("overall  " + json.dumps(summary.overall))
    if args.out:
        print(f"\nartifacts written to {args.out}/")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    run_a = load_summary(args.run_a)
    run_b = load_summary(args.run_b)
    result = compare(run_a, run_b)

    print(f"A = {result['model_a']}   B = {result['model_b']}")
    print(f"suite {result['suite']}  fidelity {result['fidelity']}   (A relative to B)")
    print("-" * 72)
    print(f"  {'task':<16} {'metric':<10} {'mean_diff':>10} {'95% CI':>22} {'verdict':>8}")
    for task, r in result["per_task"].items():
        ci = f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
        print(f"  {task:<16} {r['metric']:<10} {r['mean_diff']:>+10.4f} {ci:>22} {r['verdict']:>8}")
    o = result["overall"]
    ci = f"[{o['ci_low']:+.3f}, {o['ci_high']:+.3f}]"
    print("-" * 72)
    print(f"  {'OVERALL':<16} {'':<10} {o['mean_diff']:>+10.4f} {ci:>22} {o['verdict']:>8}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    if args.what in ("tasks", "all"):
        print("tasks:    " + ", ".join(list_tasks()))
    if args.what in ("suites", "all"):
        print("suites:")
        for slug, tasks in list_suites().items():
            print(f"  {slug:<16} {tasks}")
    if args.what in ("fidelities", "all"):
        print("fidelities:")
        for name, f in FIDELITIES.items():
            print(f"  {name:<8} examples/task={f.examples_per_task} seeds={f.seeds} lengths={f.length_steps}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="litebench", description="Cheap eval harness for small LLMs.")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a suite against a model")
    run.add_argument("--model", required=True, help="backend spec, e.g. 'oracle', 'hashstub:seed=1', 'hf:model_id=gpt2'")
    run.add_argument("--suite", default="generative_core")
    run.add_argument("--fidelity", default="proxy", choices=sorted(FIDELITIES))
    run.add_argument("--out", default=None, help="directory for summary.json + predictions.jsonl")
    run.add_argument("--no-cache", action="store_true")
    run.add_argument("--cache-dir", default=None)
    run.set_defaults(func=_cmd_run)

    cmp = sub.add_parser("compare", help="paired-bootstrap comparison of two runs")
    cmp.add_argument("run_a", help="run dir or summary.json (A)")
    cmp.add_argument("run_b", help="run dir or summary.json (B)")
    cmp.set_defaults(func=_cmd_compare)

    ls = sub.add_parser("list", help="list tasks / suites / fidelities")
    ls.add_argument("what", nargs="?", default="all", choices=["all", "tasks", "suites", "fidelities"])
    ls.set_defaults(func=_cmd_list)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
