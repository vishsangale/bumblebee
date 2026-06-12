"""Intrinsic perplexity over procedurally generated text (val-loss style)."""

from __future__ import annotations

from ...core.fidelity import Fidelity
from ...core.task import IntrinsicTask, register_task
from ...core.types import Example
from .._common import filler, seeded_rng


@register_task
class PerplexityTask(IntrinsicTask):
    slug = "perplexity"

    def build(self, *, n: int, seed: int, fidelity: Fidelity) -> list[Example]:
        examples: list[Example] = []
        for length in fidelity.length_steps:
            for i in range(n):
                rng = seeded_rng("perplexity", seed, length, i)
                text = filler(rng, max(length, 8))
                examples.append(
                    Example(
                        task=self.slug,
                        uid=f"perplexity-{seed}-{length}-{i}",
                        input=text,
                        target="",
                        length=length,
                        meta={},
                    )
                )
        return examples
