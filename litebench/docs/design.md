# litebench — design

## Goal

A **standardized, cheap evaluation harness for small/smaller LLMs** built for
quick research loops. It consolidates the five different testing styles that
grew up independently across sibling research repos into one set of interfaces:

| Style seen in the wild         | Where it came from        | Folded into litebench as |
|--------------------------------|---------------------------|--------------------------|
| Procedural proxy tasks         | bumblebee `proxy_tasks`   | `GenerativeTask` family  |
| Multiple-choice benchmarks     | bonsai-llm `lm_eval`      | `MultipleChoiceTask` + lm-eval bridge |
| Perplexity / val-loss          | crispy-sniffle, gpt-2     | `IntrinsicTask` family   |
| Multi-fidelity + cache + stats | orange-palm-tree v2       | fidelity ladder, cache, paired-bootstrap verdicts |
| Run comparison tables          | crispy `compare_training_runs` | `report.compare()` |

Design priorities, in order: **cheap to run, reproducible, dependency-light,
backend-agnostic.** The core harness imports nothing outside the stdlib. Torch,
transformers, and lm-eval are *opt-in* backends behind lazy imports, so a fresh
checkout self-tests with `python` alone.

## The four interfaces

```
Model    a backend that exposes up to three capabilities (a task uses one):
            generate(prompt)            -> Response          # generative tasks
            loglikelihood(ctx, cont)    -> LogLikelihood     # multiple-choice tasks
            token_nll(text)             -> TokenNLL          # perplexity / intrinsic
         backends: oracle, hashstub (stdlib) · huggingface, local_checkpoint (torch)

Task     builds Examples (procedural or dataset-backed) and scores model output.
            families: GenerativeTask · MultipleChoiceTask · IntrinsicTask
            each declares required_capability and owns its model-call pattern.

Suite    a named list of task slugs (e.g. "generative_core", "all").

Runner   iterates suite x seeds x examples against a Model, aggregates per-task
         metrics, and emits artifacts (summary.json + predictions.jsonl).
```

### The oracle channel

Every capability method takes an optional `gold=` keyword. **Production backends
MUST ignore it.** Only `OracleModel` reads it — it lets the runner produce a
known-perfect run so the scoring/aggregation/artifact pipeline can be verified
end-to-end without a real model. This mirrors the `answer=` affordance proven in
bumblebee's evaluator.

## Fidelity ladder

One knob trades cost for confidence (from orange-palm-tree v2's proxy/smoke/full):

| Fidelity | examples/task | seeds | length steps      | use case                |
|----------|---------------|-------|-------------------|-------------------------|
| `proxy`  | 4             | 1     | (128,)            | did I break the wiring? |
| `smoke`  | 16            | 3     | (128, 512)        | quick signal on a change|
| `full`   | 64            | 5     | (512, 2048, 8192) | a result worth quoting  |

Defaults favor "cheap": `proxy` is the default and runs in seconds on CPU.

## Cache + statistics

- **Content-addressed cache** keyed by `(model fingerprint, suite, fidelity)`.
  A repeat run is a free dict load — re-running a model on a task costs nothing.
- **Paired-bootstrap comparison.** `report.compare(run_a, run_b)` pairs
  predictions by stable example `uid` (tasks build deterministically from seed,
  so uids align across runs), then reports `mean_diff`, a bootstrap CI, a
  p-value, and a `verdict` of win / loss / tie. Two numbers in a table is not a
  result; a CI that excludes zero is.

## Layout

```
src/litebench/
  core/      types, model protocol+registry, task base+registry, suite,
             fidelity, runner, cache, stats, report
  tasks/     generative/ (mqar, needle)  mc/ (synthetic_mc)  intrinsic/ (perplexity)
  models/    oracle, hashstub (stdlib) · huggingface, local_checkpoint (lazy torch)
  bridges/   lm_eval (lazy adapter that exposes lm-eval-harness tasks)
  cli.py     run · compare · list
tests/       stdlib-runnable (also pytest-compatible) via tests/_runner.py
```

## Invariants

1. `litebench.core` and the stdlib tasks/models import **only the stdlib**.
   Heavy deps live behind lazy imports inside `models/huggingface.py`,
   `models/local_checkpoint.py`, and `bridges/lm_eval.py`.
2. Tasks are **deterministic** given `(seed, fidelity)` so example `uid`s are
   stable and runs are comparable and cacheable.
3. A `Task` owns its model-call pattern; the `Runner` stays generic and never
   special-cases a task family.

## Roadmap (post-skeleton)

- Real RULER/NoLiMa/BABILong generators ported from bumblebee.
- `huggingface` backend hardening (batching, chat templates, kv-cache reuse).
- lm-eval bridge covering hellaswag/piqa/arc with native loglikelihood.
- Optional sandboxed execution tier (orange-palm-tree v2 style) for code tasks.
