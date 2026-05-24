# Titans: Learning to Memorize at Test Time — Implementation Summary
# arxiv:2501.00663, Google Research, December 2024

## Overview

Titans introduces a neural long-term memory module (neural memory) that learns to memorize
context at test time via fast weight updates. Three integration variants are proposed: MAC
(Memory as Context), MAG (Memory as Gate), MAL (Memory as Layer). This project implements MAC.

## Model Architecture

### Neural Memory Module

The memory is a small MLP with fast weights W1, W2 (inner-loop parameters updated per token)
and projection matrices W_K, W_V, W_Q (outer-loop parameters trained via LM loss).

Memory MLP: M(x) = W2 * activation(W1 * x), where W1 and W2 are the fast weights
(in-memory state, not model parameters). Hidden size typically 64 or 128.

The surprise signal (gradient magnitude) drives the inner update:
  ℓ(M_{t-1}; x_t) = ‖ M(k_t) − v_t ‖²   (Eq. 12, associative loss)
  where k_t = x_t @ W_K, v_t = x_t @ W_V

W_K and W_V are outer-loop trained. They project tokens into key and value spaces.
The inner loop trains only W1 and W2 (the fast weights).

The inner update rule (Eq. 9-10, momentum-based gradient descent):
  S_t = η_t * S_{t-1} − θ_t * ∇ℓ(M_{t-1}; x_t)
  M_t = (1 − α_t) * M_{t-1} + S_t

where η_t (momentum), θ_t (inner learning rate), α_t (forgetting rate) are each
data-dependent scalars: sigmoid(Linear(x_t)). These are outer-loop trained.

### Differentiable Inner Loop (CRITICAL)

The inner gradient ∇ℓ must be computed as a differentiable operation so that the outer
LM loss can flow back to W_K, W_V, η_t, θ_t, α_t.

Reference implementation uses: torch.func.grad + vmap (per-sample gradient function),
with functional_call to treat W1, W2 as pure tensor inputs (not nn.Parameter).
This makes the per-token gradient a differentiable tensor, not a detached float.

Without differentiable inner loop: W_K, W_V, η_t/θ_t/α_t project weights receive no
gradient from the LM objective. Weight decay causes collapse to zero.

### MAC Integration (Memory as Context, Eq. 21-25)

Step 1: h_t = M*_{t-1}(q_t)         READ: query memory with q_t = x_t @ W_Q
Step 2: S̃^(t) = [persistent_tokens | h_t | segment_tokens]   CONCAT as prefix
Step 3: y_t = Attn(S̃^(t))           ATTENTION over extended context including h_t
Step 4: M_t = update(M_{t-1}, y_t)  WRITE: update fast weights using y_t
Step 5: o_t = y_t ⊗ M*_t(y_t)      OUTPUT: gate attention output with second memory read

Memory tokens are concatenated as explicit prefix tokens that attention can attend to.
This is NOT a residual add (which would be MAL, not MAC).

### State Lifecycle

Memory state (fast weights W1, W2, momentum S) persists across sequences within a document.
past_state = (last_update, last_momentum) is passed as an argument to the memory forward.
Memory is NOT reset between training batches (or resets only at document boundaries).

### Chunk-based Processing

Within a sequence, tokens are processed in chunks (not individually).
Associative scan over chunks enables parallelism. Chunk size ~32-128 tokens.

## Objective / Loss

Two loss terms:
1. LM cross-entropy loss (outer loop): trains W_Q, W_K, W_V, η/θ/α projections, transformer weights
2. Associative memory loss (inner loop): ℓ = ‖M(k_t) - v_t‖² trains W1, W2 per token

The inner loss drives W1/W2 fast weight updates. The outer LM loss uses the retrieved
memory context (h_t) as input to attention, so gradient flows back through the retrieval
path to W_K, W_V, and the scalar projection weights.

No separate assoc_loss_weight hyperparameter needed if the inner loop is differentiable —
the LM loss naturally propagates to all outer-loop parameters.

## Data and Preprocessing

Long context sequences. MAC provides cross-segment memory so attention context can extend
beyond the local window. Segment length determines memory persistence granularity.
Standard language modeling tokenization (BPE, GPT-2 style).

## Training Procedure

Optimizer: AdamW for outer-loop parameters (W_Q, W_K, W_V, scalar projections, transformer).
Inner-loop update: gradient descent on associative loss, executed per token or per chunk.
Batch size: sequences packed to target length (256-2048 tokens).
Warmup schedule: standard cosine LR decay with warmup.
Gradient clipping: use softclamp_grad_norm (tanh-based smooth norm clipping) for memory gradients.
Memory state reset: only at document boundaries, not every batch.

## Inference

At inference time, memory state carries over across the generation window.
Past state (W1, W2, S) is passed token by token or chunk by chunk.
MAC adds memory tokens as prefix to each attention call.

## Evaluation

Primary metric: language modeling perplexity on held-out text (FineWeb, Wikitext-103).
Baseline: same transformer backbone without memory module.
Ablations:
  - MAC vs MAL vs MAG integration variants
  - Memory hidden size (64 vs 128 vs 256)
  - With/without data-dependent scalars (η_t, θ_t, α_t)
  - State persistence: reset vs carry-over across sequences
  - Chunk size sensitivity

Long-context tasks: BABILong (fact retrieval across 1k-1M token contexts) as memory-specific eval.

## Reproducibility / Config

Key hyperparameters:
  - memory_mlp_size: hidden dim of W1/W2 (default 64)
  - n_persistent_tokens: number of persistent memory prefix tokens (paper: 4)
  - chunk_size: tokens per inner-loop chunk (paper: 32 or 64)
  - memory_layer: which transformer layers get MAC (every N layers or just layer 0)
  - inner_lr corresponds to θ_t scale (learned, initialized near 0.01)
  - momentum_init: η_t scale (learned, initialized near 0.9)
  - forgetting_init: α_t scale (learned, initialized near 0.01 meaning little forgetting)

Reference implementation: lucidrains/titans-pytorch (neural_memory.py, mac_transformer.py)
Paper equations: Section 3 (memory update), Section 4 (MAC/MAG/MAL integration)
