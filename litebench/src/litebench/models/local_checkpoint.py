"""Local-checkpoint backend for the home-grown models in the sibling repos
(gpt-2, crispy-sniffle, bonsai-llm).

This is a thin lazy-torch adapter. Because each repo's ``nn.Module`` and
tokenizer differ, you pass a ``build_fn`` import path that returns
``(model, encode, decode)``; litebench handles the eval loop. Kept minimal in
v1 — see docs/design.md roadmap for hardening.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from ..core.model import LogLikelihood, Model, Response, TokenNLL, register_backend


class LocalCheckpointModel(Model):
    capabilities = ("generate", "nll")

    def __init__(self, build: str, checkpoint_path: str, **kwargs: Any) -> None:
        import torch  # noqa: F401

        self.checkpoint_path = checkpoint_path
        self.name = f"local:{checkpoint_path}"
        module_path, _, attr = build.rpartition(".")
        build_fn: Callable[..., Any] = getattr(importlib.import_module(module_path), attr)
        self._model, self._encode, self._decode = build_fn(checkpoint_path, **kwargs)

    def fingerprint(self) -> str:
        return f"local:{self.checkpoint_path}"

    def generate(self, prompt: str, *, max_new_tokens: int = 16, gold: str | None = None) -> Response:
        import torch

        ids = torch.tensor([self._encode(prompt)])
        with torch.no_grad():
            out = self._model.generate(ids, max_new_tokens=max_new_tokens)
        text = self._decode(out[0].tolist()[len(self._encode(prompt)) :])
        return Response(text=text.strip(), output_tokens=max_new_tokens)

    def token_nll(self, text: str, *, gold: str | None = None) -> TokenNLL:
        import torch
        import torch.nn.functional as F

        ids = torch.tensor([self._encode(text)])
        if ids.shape[1] < 2:
            return TokenNLL(sum_nll=0.0, n_tokens=1)
        with torch.no_grad():
            logits = self._model(ids)
            logits = logits[0] if isinstance(logits, tuple) else logits.logits if hasattr(logits, "logits") else logits
        log_probs = F.log_softmax(logits[0, :-1], dim=-1)
        targets = ids[0, 1:]
        token_lp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        nll = -token_lp
        return TokenNLL(sum_nll=float(nll.sum().item()), n_tokens=int(nll.shape[0]))


@register_backend("local")
def _load(spec: dict[str, Any]) -> Model:
    spec = dict(spec)
    build = spec.pop("build", None)
    checkpoint_path = spec.pop("checkpoint_path", None)
    if build is None or checkpoint_path is None:
        raise ValueError("local backend requires 'build' (import path) and 'checkpoint_path'")
    return LocalCheckpointModel(build, checkpoint_path, **spec)
