"""Model backend protocol + registry.

A backend exposes up to three capabilities; a task uses exactly one:

    generate(prompt)           -> Response       generative tasks
    loglikelihood(ctx, cont)   -> LogLikelihood  multiple-choice tasks
    token_nll(text)            -> TokenNLL        perplexity / intrinsic tasks

Each method takes an optional ``gold=`` keyword. Production backends MUST ignore
it; only OracleModel reads it (see docs/design.md, "The oracle channel").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

CAPABILITIES = ("generate", "loglikelihood", "nll")


@dataclass(frozen=True)
class Response:
    text: str
    output_tokens: int = 0


@dataclass(frozen=True)
class LogLikelihood:
    logprob: float
    is_greedy: bool = False


@dataclass(frozen=True)
class TokenNLL:
    sum_nll: float
    n_tokens: int


class Model:
    """Base backend. Subclasses set ``name``/``capabilities`` and implement the
    methods they support."""

    name: str = "base"
    capabilities: tuple[str, ...] = ()

    def fingerprint(self) -> str:
        """Stable identity used for caching. Override to fold in config."""
        return self.name

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def generate(self, prompt: str, *, max_new_tokens: int = 16, gold: str | None = None) -> Response:
        raise NotImplementedError(f"{self.name} does not support generate")

    def loglikelihood(self, context: str, continuation: str, *, gold: str | None = None) -> LogLikelihood:
        raise NotImplementedError(f"{self.name} does not support loglikelihood")

    def token_nll(self, text: str, *, gold: str | None = None) -> TokenNLL:
        raise NotImplementedError(f"{self.name} does not support token_nll")


# --- backend registry -------------------------------------------------------

_LOADERS: dict[str, Callable[[dict[str, Any]], Model]] = {}


def register_backend(kind: str) -> Callable[[Callable[[dict[str, Any]], Model]], Callable[[dict[str, Any]], Model]]:
    def deco(fn: Callable[[dict[str, Any]], Model]) -> Callable[[dict[str, Any]], Model]:
        _LOADERS[kind] = fn
        return fn

    return deco


def load_model(spec: dict[str, Any]) -> Model:
    """Build a backend from a spec dict, e.g. ``{"backend": "oracle"}`` or
    ``{"backend": "hf", "model_id": "Qwen/Qwen2.5-3B-Instruct"}``."""
    import litebench.models  # noqa: F401  (registers built-in backends)

    spec = dict(spec)
    kind = spec.pop("backend", None)
    if kind is None:
        raise ValueError("model spec must include a 'backend' key")
    try:
        loader = _LOADERS[kind]
    except KeyError:
        raise ValueError(f"unknown backend {kind!r}; registered: {sorted(_LOADERS)}") from None
    return loader(spec)


def parse_model_spec(text: str) -> dict[str, Any]:
    """Parse the CLI mini-DSL ``backend[:k=v,k=v]`` into a spec dict.

    Examples::

        oracle
        hashstub:seed=1
        hf:model_id=Qwen/Qwen2.5-3B-Instruct,dtype=bfloat16
    """
    if ":" not in text:
        return {"backend": text}
    backend, rest = text.split(":", 1)
    spec: dict[str, Any] = {"backend": backend}
    for pair in rest.split(","):
        if not pair:
            continue
        key, _, value = pair.partition("=")
        spec[key] = _coerce(value)
    return spec


def _coerce(value: str) -> Any:
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    return value
