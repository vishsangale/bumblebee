"""
Post-mortem analysis of lm_titans_v2 and lm_gated_v2 runs.

Three sections:
  1. Memory ablation  — is memory live at step 20k?
  2. Param trajectory — outer-loop weights across checkpoints
  3. Activation probe  — per-token stats on a fixed eval batch
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from memory_state.lm_backbone import MemoryTransformer, MemoryTransformerConfig
from memory_state.gated_memory import GatedTitansMAC
from memory_state.titans_mac import TitansMACMemory
from memory_state.write_gate import WriteGate
from experiments.memory_state.data import TokenDataset

# ── Run directories ────────────────────────────────────────────────────────────
TITANS_DIR = REPO_ROOT / "outputs/memory_state/train/memory_lm_100m/2026-04-28/22-48-04"
GATED_DIR  = REPO_ROOT / "outputs/memory_state/train/memory_lm_100m/2026-04-29/00-34-14"
BASELINE_DIR = REPO_ROOT / "outputs/memory_state/train/memory_lm_100m/2026-04-28/03-31-11"

CKPT_STEPS = [1000, 3000, 5000, 10000, 15000, 20000]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model config (same for all three runs) ────────────────────────────────────
MODEL_CFG = MemoryTransformerConfig(
    vocab_size=50257, d_model=768, n_heads=12, n_layers=12,
    d_ffn=3072, max_seq_len=2048, dropout=0.0,
    memory_mlp_size=64, memory_layer=0, memory_decay_init=0.99,
)


def load_ckpt(run_dir: Path, step: int, use_memory: bool, gate_disabled: bool = False) -> MemoryTransformer:
    path = run_dir / "checkpoints" / f"step_{step:07d}.pt"
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = MemoryTransformer(MODEL_CFG, use_memory=use_memory)
    if use_memory and gate_disabled:
        for m in model.memory_modules:
            m.gate.set_force_open(True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(DEVICE)


def eval_loss(model: MemoryTransformer, tokens: Tensor) -> float:
    B, Tp1 = tokens.shape
    T = Tp1 - 1
    input_ids = tokens[:, :T]
    targets    = tokens[:, 1:]
    model.reset_memory()
    with torch.no_grad():
        logits = model(input_ids)
    return F.cross_entropy(logits.reshape(-1, MODEL_CFG.vocab_size), targets.reshape(-1)).item()


def get_fixed_batch(n: int = 4, seq_len: int = 256) -> Tensor:
    data_path = REPO_ROOT / "data" / "fineweb_train.bin"
    ds = TokenDataset(data_path, seq_len)
    # Use a fixed offset deep into the dataset so it wasn't in early training
    offset = 42_000_000
    return ds.get_batch(offset, n, DEVICE)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Memory ablation at step 20k
# ══════════════════════════════════════════════════════════════════════════════

def ablation_memory_dead(tokens: Tensor) -> None:
    print("\n" + "═" * 60)
    print("SECTION 1 — Memory ablation at step 20k")
    print("═" * 60)
    print("Question: is memory contributing to predictions at step 20k,")
    print("or has it converged to a near-zero contribution?")
    print()

    for label, run_dir, gate_disabled in [
        ("lm_titans_v2", TITANS_DIR, True),
        ("lm_gated_v2",  GATED_DIR,  False),
    ]:
        model_full = load_ckpt(run_dir, 20000, use_memory=True, gate_disabled=gate_disabled)
        loss_full  = eval_loss(model_full, tokens)

        # Ablation: zero out the gate_contribs add by patching read_current → zeros
        orig_read_current = TitansMACMemory.read_current
        def zero_read_current(self, query: Tensor) -> Tensor:
            return torch.zeros_like(query)
        TitansMACMemory.read_current = zero_read_current

        model_ablated = load_ckpt(run_dir, 20000, use_memory=True, gate_disabled=gate_disabled)
        loss_ablated  = eval_loss(model_ablated, tokens)
        TitansMACMemory.read_current = orig_read_current

        delta = loss_ablated - loss_full
        verdict = "MEMORY IS LIVE" if delta > 0.01 else ("MARGINAL" if delta > 0.001 else "MEMORY IS DEAD")
        print(f"{label}:")
        print(f"  full model loss:    {loss_full:.4f}")
        print(f"  memory zeroed loss: {loss_ablated:.4f}")
        print(f"  Δloss (ablated-full): {delta:+.4f}  →  {verdict}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Outer-loop parameter trajectories
# ══════════════════════════════════════════════════════════════════════════════

def param_norm(model: nn.Module, name: str) -> float:
    for n, p in model.named_parameters():
        if n == name:
            return p.data.norm().item()
    return float("nan")


def param_val(model: nn.Module, name: str) -> float:
    """Return scalar value for single-element params (bias, log_decay)."""
    for n, p in model.named_parameters():
        if n == name:
            return p.data.item() if p.numel() == 1 else p.data.norm().item()
    return float("nan")


def param_trajectories() -> None:
    print("\n" + "═" * 60)
    print("SECTION 2 — Outer-loop parameter trajectories")
    print("═" * 60)

    # --- 2a: W_Q, W_K, W_V, scalar projections across steps ---
    print("\n-- 2a: Memory projection norms (titans) --")
    header = f"{'step':>6}  {'W_Q':>8}  {'W_K':>8}  {'W_V':>8}  {'eta_w':>8}  {'eta_b':>8}  {'th_w':>8}  {'th_b':>8}  {'al_w':>8}  {'al_b':>8}"
    print(header)
    for step in CKPT_STEPS:
        m = load_ckpt(TITANS_DIR, step, use_memory=True, gate_disabled=True)
        prefix = "memory_modules.0.memory."
        wq = param_norm(m, prefix + "W_Q.weight")
        wk = param_norm(m, prefix + "W_K.weight")
        wv = param_norm(m, prefix + "W_V.weight")
        eta_w = param_norm(m, prefix + "eta_proj.weight")
        eta_b = param_val(m,  prefix + "eta_proj.bias")
        th_w  = param_norm(m, prefix + "theta_proj.weight")
        th_b  = param_val(m,  prefix + "theta_proj.bias")
        al_w  = param_norm(m, prefix + "alpha_proj.weight")
        al_b  = param_val(m,  prefix + "alpha_proj.bias")
        print(f"{step:>6}  {wq:>8.4f}  {wk:>8.4f}  {wv:>8.4f}  {eta_w:>8.4f}  {eta_b:>8.4f}  {th_w:>8.4f}  {th_b:>8.4f}  {al_w:>8.4f}  {al_b:>8.4f}")

    print("\n-- 2b: Memory projection norms (gated) --")
    print(header)
    for step in CKPT_STEPS:
        m = load_ckpt(GATED_DIR, step, use_memory=True, gate_disabled=False)
        prefix = "memory_modules.0.memory."
        wq = param_norm(m, prefix + "W_Q.weight")
        wk = param_norm(m, prefix + "W_K.weight")
        wv = param_norm(m, prefix + "W_V.weight")
        eta_w = param_norm(m, prefix + "eta_proj.weight")
        eta_b = param_val(m,  prefix + "eta_proj.bias")
        th_w  = param_norm(m, prefix + "theta_proj.weight")
        th_b  = param_val(m,  prefix + "theta_proj.bias")
        al_w  = param_norm(m, prefix + "alpha_proj.weight")
        al_b  = param_val(m,  prefix + "alpha_proj.bias")
        print(f"{step:>6}  {wq:>8.4f}  {wk:>8.4f}  {wv:>8.4f}  {eta_w:>8.4f}  {eta_b:>8.4f}  {th_w:>8.4f}  {th_b:>8.4f}  {al_w:>8.4f}  {al_b:>8.4f}")

    # scalar bias → sigmoid → actual default η/θ/α
    print("\n-- 2c: Scalar default values at step 20k (sigmoid of bias) --")
    for label, run_dir, gd in [("titans", TITANS_DIR, True), ("gated", GATED_DIR, False)]:
        m = load_ckpt(run_dir, 20000, use_memory=True, gate_disabled=gd)
        prefix = "memory_modules.0.memory."
        eb = param_val(m, prefix + "eta_proj.bias")
        tb = param_val(m, prefix + "theta_proj.bias")
        ab = param_val(m, prefix + "alpha_proj.bias")
        eta_default   = torch.sigmoid(torch.tensor(eb)).item()
        theta_default = torch.sigmoid(torch.tensor(tb)).item()
        alpha_default = torch.sigmoid(torch.tensor(ab)).item()
        print(f"  {label}: η={eta_default:.4f}  θ={theta_default:.4f}  α={alpha_default:.4f}  (paper init: η=0.9, θ=0.1, α=0.01)")

    # --- 2d: WriteGate params (gated only) ---
    print("\n-- 2d: WriteGate parameter evolution (gated only) --")
    gate_header = f"{'step':>6}  {'gate_w':>10}  {'gate_bias':>10}  {'log_decay':>10}  {'decay_rate':>10}"
    print(gate_header)
    for step in CKPT_STEPS:
        m = load_ckpt(GATED_DIR, step, use_memory=True, gate_disabled=False)
        gprefix = "memory_modules.0.gate."
        gw  = param_norm(m, gprefix + "linear.weight")
        gb  = param_val(m,  gprefix + "linear.bias")
        ld  = param_val(m,  gprefix + "log_decay")
        dr  = float(torch.exp(-torch.exp(torch.tensor(ld))).item())
        print(f"{step:>6}  {gw:>10.4f}  {gb:>10.4f}  {ld:>10.4f}  {dr:>10.4f}")

    # --- 2e: LayerNorm gamma norms at step 20k vs baseline ---
    print("\n-- 2e: LayerNorm γ norms at step 20k (compare titans/gated/baseline) --")
    base = load_ckpt(BASELINE_DIR, 20000, use_memory=False)
    tit  = load_ckpt(TITANS_DIR,   20000, use_memory=True, gate_disabled=True)
    gat  = load_ckpt(GATED_DIR,    20000, use_memory=True, gate_disabled=False)

    ln_header = f"{'layer':>6}  {'param':>20}  {'baseline':>10}  {'titans':>10}  {'gated':>10}"
    print(ln_header)
    for i in range(12):
        for suffix in [f"blocks.{i}.ln1.weight", f"blocks.{i}.ln2.weight"]:
            b_n = param_norm(base, suffix)
            t_n = param_norm(tit,  suffix)
            g_n = param_norm(gat,  suffix)
            print(f"{i:>6}  {suffix:>20}  {b_n:>10.4f}  {t_n:>10.4f}  {g_n:>10.4f}")

    # --- 2f: Memory buffer state at step 20k ---
    print("\n-- 2f: Memory buffer norms at step 20k --")
    for label, run_dir, gd in [("titans", TITANS_DIR, True), ("gated", GATED_DIR, False)]:
        m = load_ckpt(run_dir, 20000, use_memory=True, gate_disabled=gd)
        mem = m.memory_modules[0].memory
        w1n = mem.W1.norm().item()
        w2n = mem.W2.norm().item()
        m1n = mem.m1.norm().item()
        m2n = mem.m2.norm().item()
        # expected init norms: W~0.02*sqrt(H*size), m=0
        w1_init = 0.02 * math.sqrt(64 * 768)
        print(f"  {label}: W1={w1n:.4f} (init≈{w1_init:.4f})  W2={w2n:.4f}  m1={m1n:.6f}  m2={m2n:.6f}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Activation probe on fixed batch
# ══════════════════════════════════════════════════════════════════════════════

def activation_probe(tokens: Tensor) -> None:
    print("\n" + "═" * 60)
    print("SECTION 3 — Activation probe on fixed eval batch")
    print("═" * 60)
    B, Tp1 = tokens.shape
    T = Tp1 - 1
    input_ids = tokens[:, :T]

    for label, run_dir, gate_disabled in [
        ("lm_titans_v2", TITANS_DIR, True),
        ("lm_gated_v2",  GATED_DIR,  False),
    ]:
        print(f"\n--- {label} ---")
        model = load_ckpt(run_dir, 20000, use_memory=True, gate_disabled=gate_disabled)
        model.reset_memory()

        # Intercept gate, surprise, eta/theta/alpha, memory contribution magnitude
        gate_vals:    list[Tensor] = []
        surprise_vals: list[Tensor] = []
        mem_contrib_norms: list[float] = []
        attn_out_norms:    list[float] = []
        eta_vals:  list[float] = []
        theta_vals: list[float] = []
        alpha_vals: list[float] = []

        orig_compute_surprise = TitansMACMemory.compute_surprise
        orig_read_current     = TitansMACMemory.read_current

        def hooked_compute_surprise(self_mem, token):
            with torch.no_grad():
                eta_t   = torch.sigmoid(self_mem.eta_proj(token)).mean().item()
                theta_t = torch.sigmoid(self_mem.theta_proj(token)).mean().item()
                alpha_t = torch.sigmoid(self_mem.alpha_proj(token)).mean().item()
            eta_vals.append(eta_t)
            theta_vals.append(theta_t)
            alpha_vals.append(alpha_t)
            return orig_compute_surprise(self_mem, token)

        def hooked_read_current(self_mem, query):
            result = orig_read_current(self_mem, query)
            # Store norm relative to query norm as utilization ratio
            mem_contrib_norms.append(result.norm().item() / (query.norm().item() + 1e-8))
            return result

        TitansMACMemory.compute_surprise = hooked_compute_surprise
        TitansMACMemory.read_current     = hooked_read_current

        with torch.no_grad():
            model(input_ids)

        TitansMACMemory.compute_surprise = orig_compute_surprise
        TitansMACMemory.read_current     = orig_read_current

        gate_acts = model.get_gate_activations()

        # Summarize
        if gate_acts and gate_acts[0] is not None:
            g = gate_acts[0]  # (T, B, 1)
            g_flat = g.reshape(-1).cpu()
            print(f"  gate mean={g_flat.mean():.4f}  std={g_flat.std():.4f}  "
                  f"min={g_flat.min():.4f}  max={g_flat.max():.4f}")
            # Distribution buckets
            buckets = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 1.0)]
            dist_str = "  gate distribution: "
            for lo, hi in buckets:
                frac = ((g_flat >= lo) & (g_flat < hi)).float().mean().item()
                dist_str += f"[{lo:.1f}-{hi:.1f}]={frac:.2f}  "
            print(dist_str)
        else:
            print("  gate: force_open=True (titans baseline, always 1.0)")

        if eta_vals:
            print(f"  η_t (momentum): mean={sum(eta_vals)/len(eta_vals):.4f}  "
                  f"std={torch.tensor(eta_vals).std().item():.4f}")
            print(f"  θ_t (lr):       mean={sum(theta_vals)/len(theta_vals):.4f}  "
                  f"std={torch.tensor(theta_vals).std().item():.4f}")
            print(f"  α_t (forget):   mean={sum(alpha_vals)/len(alpha_vals):.4f}  "
                  f"std={torch.tensor(alpha_vals).std().item():.4f}")

        if mem_contrib_norms:
            mc = torch.tensor(mem_contrib_norms)
            print(f"  memory contribution / query norm: mean={mc.mean():.4f}  "
                  f"std={mc.std():.4f}  min={mc.min():.4f}  max={mc.max():.4f}")

        # Attention weight on prefix tokens (h-tokens) vs content tokens
        print(f"  (prefix attention analysis: see h_token_attn_weight below)")
        _h_token_attention(model, input_ids, label)


def _h_token_attention(model: MemoryTransformer, input_ids: Tensor, label: str) -> None:
    """Compute mean attention weight to h-token prefix vs content tokens."""
    T = input_ids.shape[1]
    attn_weights_to_prefix: list[float] = []

    # Temporarily patch CausalSelfAttention.forward to capture attention weights
    from memory_state.lm_backbone import CausalSelfAttention
    import math
    orig_forward = CausalSelfAttention.forward

    def forward_with_capture(self_attn, x: Tensor, prefix: Tensor | None = None):
        if prefix is None:
            return orig_forward(self_attn, x, prefix)
        # Replicate forward, capture attention weights
        B, T_p, C = prefix.shape
        T_x = x.shape[1]
        x_full = torch.cat([prefix, x], dim=1)
        T_all  = T_p + T_x
        q, k, v = self_attn.qkv(x_full).split(C, dim=-1)
        h = self_attn.n_heads
        hd = self_attn.head_dim
        q = q.view(B, T_all, h, hd).transpose(1, 2)
        k = k.view(B, T_all, h, hd).transpose(1, 2)
        v = v.view(B, T_all, h, hd).transpose(1, 2)
        scale = math.sqrt(hd)
        att = (q @ k.transpose(-2, -1)) / scale
        from memory_state.lm_backbone import _mac_causal_mask
        mask = _mac_causal_mask(T_p, T_x, x.device)
        att = att.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        att_w = F.softmax(att, dim=-1)  # (B, H, T_all, T_all)
        # Content tokens' attention to prefix: att_w[:, :, T_p:, :T_p]
        prefix_weight = att_w[:, :, T_p:, :T_p].mean().item()
        attn_weights_to_prefix.append(prefix_weight)
        out = (att_w @ v).transpose(1, 2).contiguous().view(B, T_all, C)
        out = self_attn.out(out)
        return out[:, T_p:, :]

    CausalSelfAttention.forward = forward_with_capture
    model.reset_memory()
    with torch.no_grad():
        model(input_ids)
    CausalSelfAttention.forward = orig_forward

    if attn_weights_to_prefix:
        w = attn_weights_to_prefix[0]
        expected_uniform = 1.0 / (T + T)  # 1/(T_prefix + T_content), rough
        print(f"  h-token prefix attention weight: {w:.4f}  "
              f"(uniform baseline ≈ {1.0/T:.4f})")


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print("Loading fixed eval batch...")
    tokens = get_fixed_batch(n=4, seq_len=256)
    print(f"Batch shape: {tokens.shape}")

    ablation_memory_dead(tokens)
    param_trajectories()
    activation_probe(tokens)
