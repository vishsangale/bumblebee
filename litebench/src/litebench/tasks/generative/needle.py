"""Needle-in-a-haystack single-fact retrieval (a RULER-style proxy)."""

from __future__ import annotations

from ...core.fidelity import Fidelity
from ...core.task import GenerativeTask, register_task
from ...core.types import Example
from .._common import filler, seeded_rng

_LABELS = ("amber", "cobalt", "crimson", "verdant", "saffron", "indigo", "ivory", "onyx")


@register_task
class NeedleTask(GenerativeTask):
    slug = "needle"
    match_mode = "contains"

    def build(self, *, n: int, seed: int, fidelity: Fidelity) -> list[Example]:
        examples: list[Example] = []
        for length in fidelity.length_steps:
            for i in range(n):
                rng = seeded_rng("needle", seed, length, i)
                label = rng.choice(_LABELS)
                number = rng.randrange(10000, 99999)
                needle = f"The magic number for {label} is {number}."
                before = filler(rng, rng.randrange(0, max(length, 1)))
                after = filler(rng, max(length - len(before.split()), 0))
                prompt = (
                    f"{before} {needle} {after}\n"
                    f"What is the magic number for {label}? Answer with the number only."
                )
                examples.append(
                    Example(
                        task=self.slug,
                        uid=f"needle-{seed}-{length}-{i}",
                        input=prompt,
                        target=str(number),
                        length=length,
                        meta={"max_new_tokens": 8, "label": label},
                    )
                )
        return examples
