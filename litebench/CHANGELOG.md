# Changelog

## 0.1.0 — initial skeleton

First working v1 of the standardized cheap-eval harness.

- **Core (stdlib-only):** `Model` backend protocol + registry; `Task` base with
  `GenerativeTask` / `MultipleChoiceTask` / `IntrinsicTask` families; suite
  registry; `proxy`/`smoke`/`full` fidelity ladder; content-addressed run cache;
  paired-bootstrap comparison with win/loss/tie verdicts; `runner.run_suite`;
  `summary.json` + `predictions.jsonl` artifacts and `report.compare`.
- **Backends:** `oracle` and `hashstub` (stdlib); `hf` (huggingface) and `local`
  (local checkpoint) behind lazy torch imports.
- **Tasks:** `mqar`, `needle`, `synthetic_mc`, `perplexity`.
- **Bridge:** lazy `lm_eval` adapter exposing lm-evaluation-harness tasks as
  litebench multiple-choice tasks.
- **CLI:** `litebench run | compare | list`.
- **Tests:** stdlib-runnable (`tests/_runner.py`) and pytest-compatible.
