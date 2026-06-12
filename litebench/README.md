# litebench

A **cheap, dependency-light evaluation harness for small/smaller LLMs**, built
for quick research loops. It standardizes the five testing styles that grew up
independently across sibling research repos into one set of interfaces — so a
124M GPT-2, a Qwen2.5-3B, or a from-scratch checkpoint all run through the same
CLI, cache, and statistical comparison.

> The core harness imports **nothing outside the Python stdlib**. Torch,
> transformers, and lm-eval are opt-in backends behind lazy imports — a fresh
> checkout self-tests with `python` alone.

## Why

Across the research repos, "testing a model" meant five different things:
procedural proxy tasks (bumblebee), multiple-choice benchmarks via lm-eval
(bonsai-llm), perplexity/val-loss (crispy-sniffle, gpt-2), and multi-fidelity
hypothesis verification with statistical verdicts (orange-palm-tree v2). Each
repo reinvented the model adapter, the config, the metric, and the reporting.
litebench is the shared substrate underneath all of them.

## Install

```bash
pip install -e .              # core only (stdlib)
pip install -e ".[hf]"        # + huggingface backend (torch, transformers)
pip install -e ".[lm-eval]"   # + lm-evaluation-harness bridge
pip install -e ".[dev]"       # + pytest
```

## Quickstart

```bash
# run a suite (proxy fidelity = seconds on CPU); oracle = pipeline sanity check
litebench run --model oracle   --suite generative_core --fidelity proxy
litebench run --model hashstub:seed=0 --suite all --fidelity smoke --out runs/stub

# a real small model
litebench run --model hf:model_id=gpt2 --suite intrinsic_core --fidelity smoke --out runs/gpt2

# compare two runs with a paired-bootstrap verdict (not just two numbers)
litebench run --model hashstub:seed=0 --suite generative_core --out runs/a
litebench run --model hashstub:seed=1 --suite generative_core --out runs/b
litebench compare runs/a runs/b

litebench list   # tasks, suites, fidelities
```

Python API:

```python
from litebench import load_model, run_suite, compare

a = run_suite(load_model({"backend": "hashstub", "seed": 0}), "all", "smoke")
b = run_suite(load_model({"backend": "hashstub", "seed": 1}), "all", "smoke")
print(compare(a, b)["overall"])   # {'mean_diff':..., 'ci_low':..., 'verdict': 'tie'}
```

## Concepts

| Piece | What it is |
|-------|-----------|
| **Model** | A backend exposing up to three capabilities — `generate`, `loglikelihood`, `token_nll`. Backends: `oracle`, `hashstub` (stdlib), `hf`, `local` (torch). |
| **Task** | Builds `Example`s (procedural or dataset-backed) and scores output. Families: `GenerativeTask`, `MultipleChoiceTask`, `IntrinsicTask`. |
| **Suite** | A named list of task slugs (`generative_core`, `mc_core`, `intrinsic_core`, `all`). |
| **Fidelity** | `proxy` / `smoke` / `full` — one knob trading cost for confidence. |
| **Cache** | Content-addressed by `(model fingerprint, suite, fidelity)`. A repeat run is a free dict load. |
| **compare()** | Pairs predictions by stable `uid`, runs a paired bootstrap, returns a win/loss/tie verdict with a CI. |

Built-in tasks: `mqar`, `needle` (generative), `synthetic_mc` (multiple-choice),
`perplexity` (intrinsic). Standard academic benchmarks come in via
`litebench.bridges.lm_eval.register_lm_eval_task("hellaswag")`.

See [docs/design.md](docs/design.md) for the full design and roadmap.

## Testing

```bash
python tests/_runner.py    # stdlib runner, no deps
pytest                     # if installed
```

## License

MIT.
