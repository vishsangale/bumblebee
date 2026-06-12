"""OracleModel: an omniscient test backend that reads the oracle ``gold`` channel.

Used to produce a known-perfect run so the scoring/aggregation/artifact pipeline
can be verified end-to-end. Not a real model.
"""

from __future__ import annotations

from typing import Any

from ..core.model import LogLikelihood, Model, Response, TokenNLL, register_backend


class OracleModel(Model):
    name = "oracle"
    capabilities = ("generate", "loglikelihood", "nll")

    def generate(self, prompt: str, *, max_new_tokens: int = 16, gold: str | None = None) -> Response:
        text = gold if gold is not None else ""
        return Response(text=text, output_tokens=len(text.split()))

    def loglikelihood(self, context: str, continuation: str, *, gold: str | None = None) -> LogLikelihood:
        # high logprob for the correct continuation, very low otherwise
        if gold is not None and continuation.strip() == gold.strip():
            return LogLikelihood(logprob=0.0, is_greedy=True)
        return LogLikelihood(logprob=-1e9, is_greedy=False)

    def token_nll(self, text: str, *, gold: str | None = None) -> TokenNLL:
        n = max(len(text.split()), 1)
        return TokenNLL(sum_nll=0.0, n_tokens=n)


@register_backend("oracle")
def _load(spec: dict[str, Any]) -> Model:
    return OracleModel()
