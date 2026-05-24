# Titans MAC — Implementation Plan (paper-to-code)
# Generated: 2026-04-29
# Paper: arxiv:2501.00663  |  Reference: lucidrains/titans-pytorch

---

## Paper Requirements vs. Repo State

### Gap Map Summary

No source-code files (`src/`, `experiments/`, `conf/`) match the paper's key model, objective,
or reproducibility requirements. Matches exist only in docs. This confirms the implementation
is architecturally diverged, not just buggy.

### Requirements Extracted from Paper

| Category | Requirement | Status in repo |
|---|---|---|
| **model** | Memory MLP (W1, W2) as fast weights via `functional_call` | WRONG — uses `nn.Parameter` with `.mul_()` |
| **model** | `torch.func.grad + vmap` for differentiable per-sample inner gradient | MISSING |
| **model** | W_K, W_V, W_Q as outer-loop `nn.Linear` (receive LM gradient) | BROKEN — W_K/W_V detached |
| **model** | η_t, θ_t, α_t as `sigmoid(Linear(x_t))` in gradient path | BROKEN — computed in `no_grad`, stored as `.item()` |
| **model** | MAC: h_t concatenated as prefix tokens before attention | WRONG — added as residual (= MAL) |
| **model** | State (W1, W2, S) persists across sequences | WRONG — `reset_memory()` called every batch |
| **model** | Chunk-based processing with associative scan | MISSING — per-token Python loop |
| **objective** | Inner loss: `‖M(W_K(x)) − W_V(x)‖²` (associative, not reconstruction) | Fixed in v2 but gradient path broken |
| **objective** | Outer LM loss flows through retrieval → W_K/W_V/scalars | BROKEN — no gradient path |
| **training** | Outer optimizer: AdamW on W_Q/W_K/W_V/scalars/transformer | Partial — scalars receive no grad |
| **training** | Inner update: gradient descent on associative loss per chunk | WRONG — per-token, not differentiable |
| **training** | `softclamp_grad_norm` (tanh-based) for memory gradients | WRONG — hard `nn.utils.clip_grad_norm_` |
| **training** | State reset only at document boundaries | WRONG — reset every 256-token batch |
| **evaluation** | Ablation: zero memory vs. full memory loss delta | Done in postmortem but not as eval fixture |
| **evaluation** | BABILong long-context fact retrieval | Partially implemented (`eval_babi.py`) |

---

## Missing Details and Uncertain Assumptions

1. **Chunk size**: Paper uses associative scan. Chunk size not specified exactly; reference uses 32–128. Assume 64 as default.
2. **n_persistent_tokens**: Paper mentions persistent tokens as prefix. Reference uses 4. Needs config.
3. **State reset policy**: Paper says cross-segment memory. Assume reset at document boundaries during training. For our 256-token sequences (no document structure), this means carry state across all batches in epoch — validate with loss curve shape.
4. **Which layers get MAC**: Reference applies memory at every transformer layer. We use only layer 0. This is a valid design choice but differs from reference.
5. **Outer assoc_loss_weight**: With differentiable inner loop, no separate weight needed. LM loss naturally flows to W_K/W_V through retrieved context. Set to 0.0 when switching to torch.func.grad path.

---

## Staged Implementation Plan

### Stage 1 — Rewrite `titans_mac.py` with differentiable inner loop
**Goal**: Replace `nn.Parameter` fast weights + in-place updates with `functional_call` + `torch.func.grad`.
This is the root fix: every other bug flows from this architectural decision.

**Files**: `src/memory_state/titans_mac.py`

**Concrete changes**:
1. Store W1, W2 as plain tensors (not `nn.Parameter`) in a `MemoryState` dataclass alongside momentum S.
2. Define `forward_and_loss(params, k_t, v_t)` as a pure function: `loss = MSE(mlp(params, k_t), v_t)`.
3. Use `grad_fn = torch.func.grad(forward_and_loss, has_aux=True)` to get differentiable gradient tensor.
4. Vectorize over batch: `per_sample_grad_fn = torch.func.vmap(grad_fn)`.
5. Compute per-token/chunk update: `grad_t = per_sample_grad_fn(W1, W2, k_t, v_t)`.
6. Compute η_t, θ_t, α_t as `sigmoid(Linear(x_t))` — these are regular tensors in the autograd graph.
7. Apply update: `S_t = η_t * S_{t-1} - θ_t * grad_t`; `W_t = (1-α_t) * W_{t-1} + S_t`.
8. Return W_t, S_t as new state (no in-place ops).

**Validation**: After this change, confirm W_K and W_V receive gradient from LM loss. Run:
```python
loss.backward()
assert model.memory.W_K.weight.grad is not None
assert model.memory.W_K.weight.grad.abs().max() > 1e-8
```

**What to delete**: `WriteGate`, `write_gate.py`, `gated_memory.py` — the data-dependent θ_t IS the write gate. With this architecture, a separate WriteGate module is redundant and broken.

---

### Stage 2 — Fix MAC integration in `lm_backbone.py`
**Goal**: Change from residual-add (MAL) to concat-as-prefix (MAC).

**Files**: `src/memory_state/lm_backbone.py`

**Concrete changes**:
1. Before each transformer block, call `h_t = memory.read(q_t)` to get memory context tokens.
2. Concatenate `h_t` as prefix: `extended = torch.cat([h_t, segment_tokens], dim=1)`.
3. Extend attention mask to cover prefix positions (causal within segment, full attention to prefix).
4. Run `y_t = block(extended)[:, n_prefix:, :]` — slice out the segment output.
5. Write back: `state = memory.write(state, y_t)`.
6. Output gate: `o_t = y_t * memory.read(state, y_t)`.

**Risk**: Extending the attention mask requires verifying that the existing GPT block supports
custom mask shapes. Check `block.attn.forward()` signature for `attn_mask` or `key_padding_mask`.

**Validation**: Run a forward pass with batch=1, seq=16, check that output shape is correct and
that attention activations differ from the no-memory baseline (not just residual-shifted).

---

### Stage 3 — Fix state lifecycle in training script
**Goal**: Stop calling `reset_memory()` every batch. Pass state across batches.

**Files**: `experiments/memory_state/train_memory.py`

**Concrete changes**:
1. Initialize `state = model.memory.init_state(batch_size)` once before the training loop.
2. Pass `state` to `model.forward(x, state=state)` and receive updated `state` back.
3. Detach state at batch boundaries to prevent gradient accumulation across batches: `state = state.detach()`.
4. Reset state only when document boundaries are encountered (for now: never, since FineWeb sequences have no structure — this is an approximation but better than resetting every 256 tokens).

**Validation**: Check that momentum norm is non-zero and growing over the first 100 steps (plot `state.S.norm()` vs step).

---

### Stage 4 — Wire evaluation
**Goal**: Add ablation and long-context eval as first-class fixtures.

**Files**: `experiments/memory_state/eval_memory.py` (new or extend existing)

**Items**:
1. **Memory ablation fixture**: Zero out memory reads and measure loss delta. If delta < 0.01 nats, memory is informationally dead.
2. **Weight trajectory**: Log W_K/W_V/W_Q norms, η/θ/α bias values every 500 steps via tensorboard.
3. **BABILong subset**: Run at least the 1k and 8k context tasks after training.
4. **Baseline comparison**: Always compare against the no-memory GPT backbone at the same step count.

---

### Stage 5 — Validate and queue training
**Goal**: Confirm fixed architecture trains correctly before a full 20k run.

**Steps**:
1. Run 1k-step smoke test: `lm_titans_v3` config with fixed implementation.
2. Check: W_K/W_V grad norms > 1e-6, scalar param grad norms > 1e-6, momentum norm > 0.
3. Check: memory ablation Δloss > 0.05 nats by step 1k (memory contributing).
4. If smoke test passes: queue 20k run and compare against `lm_baseline_20k`.
5. If smoke test fails: run Stage 1 validation checklist before queuing.

---

## Eval Checklist

### Must Have
- [ ] Reproduce: titans loss < baseline loss at step 5k AND step 20k
- [ ] Ablation: memory zeroed → loss increases by > 0.1 nats (memory is contributing)
- [ ] Smoke test passes at 1k steps before full run

### Ablations
- [ ] MAC vs. MAL: compare loss with concat-prefix vs. residual-add integration
- [ ] State persistence: reset-every-batch vs. carry-across-batches
- [ ] Data-dependent scalars: learned η/θ/α vs. fixed
- [ ] Chunk size: 32 vs. 64 vs. 128

### Efficiency
- [ ] Measure training step time: MAC + torch.func.grad vs. baseline (expect ~1.3–1.8x slower)
- [ ] Peak memory overhead from functional grad computation

---

## Files to Touch (in order)

1. `src/memory_state/titans_mac.py` — full rewrite (Stage 1)
2. `src/memory_state/lm_backbone.py` — MAC integration fix (Stage 2)
3. `experiments/memory_state/train_memory.py` — state lifecycle fix (Stage 3)
4. `conf/trainer/memory_lm.yaml` — set `assoc_loss_weight: 0.0` (no longer needed)
5. `experiments/memory_state/eval_memory.py` — add fixtures (Stage 4)

**Delete**:
- `src/memory_state/write_gate.py`
- `src/memory_state/gated_memory.py`
- `conf/experiment/lm_gated.yaml` (gated variant is superseded by data-dependent scalars)

---

## What We Are NOT Implementing (scope boundary)

- Chunk-based associative scan: implement as sequential chunk loop first, optimize later
- MAG and MAL variants: focus on MAC only
- Hyper connections (lucidrains extension): not in the paper, skip
- Rotary embeddings for memory positions: start with learned absolute position embeddings
