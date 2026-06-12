"""HashStubModel: a deterministic, dependency-free pseudo-model.

It ignores the oracle ``gold`` channel and derives outputs by hashing its
inputs, so it is reproducible but "dumb" (≈chance accuracy). Two stubs with
different ``seed``s behave like two different models, which is handy for
exercising the comparison/statistics path without torch.
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..core.model import LogLikelihood, Model, Response, TokenNLL, register_backend


def _h(*parts: object) -> int:
    raw = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


class HashStubModel(Model):
    capabilities = ("generate", "loglikelihood", "nll")

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.name = f"hashstub:{self.seed}"

    def fingerprint(self) -> str:
        return f"hashstub:seed={self.seed}"

    def generate(self, prompt: str, *, max_new_tokens: int = 16, gold: str | None = None) -> Response:
        token = f"tok{_h(self.seed, 'gen', prompt) % 100}"
        return Response(text=token, output_tokens=1)

    def loglikelihood(self, context: str, continuation: str, *, gold: str | None = None) -> LogLikelihood:
        # deterministic logprob in (-10, 0]
        magnitude = (_h(self.seed, "ll", context, continuation) % 1000) / 100.0
        return LogLikelihood(logprob=-magnitude, is_greedy=False)

    def token_nll(self, text: str, *, gold: str | None = None) -> TokenNLL:
        n = max(len(text.split()), 1)
        per_token = 0.5 + (_h(self.seed, "nll", text) % 450) / 100.0  # ~[0.5, 5.0)
        return TokenNLL(sum_nll=per_token * n, n_tokens=n)


@register_backend("hashstub")
def _load(spec: dict[str, Any]) -> Model:
    return HashStubModel(seed=int(spec.get("seed", 0)))
