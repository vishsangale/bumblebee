"""MQAR — multi-query associative recall (key/value lookup under interference).

Adapted from bumblebee's proxy task. Cheap, dataset-free, fully reproducible.
"""

from __future__ import annotations

from ...core.fidelity import Fidelity
from ...core.task import GenerativeTask, register_task
from ...core.types import Example
from .._common import filler, seeded_rng

_N_PAIRS = 8


@register_task
class MQARTask(GenerativeTask):
    slug = "mqar"
    match_mode = "exact"

    def build(self, *, n: int, seed: int, fidelity: Fidelity) -> list[Example]:
        examples: list[Example] = []
        for length in fidelity.length_steps:
            for i in range(n):
                rng = seeded_rng("mqar", seed, length, i)
                keys = [f"k{rng.randrange(1000):03d}" for _ in range(_N_PAIRS)]
                values = [f"v{rng.randrange(1000):03d}" for _ in range(_N_PAIRS)]
                pairs = list(zip(keys, values))
                rng.shuffle(pairs)
                memo = " ".join(f"{k}={v}" for k, v in pairs)
                pad = filler(rng, max(length - len(memo.split()), 0))
                query_idx = rng.randrange(_N_PAIRS)
                qk, qv = keys[query_idx], values[query_idx]
                prompt = (
                    f"Memorize these key=value pairs: {memo}. {pad}\n"
                    f"What is the value for key {qk}? Answer with the value only."
                )
                examples.append(
                    Example(
                        task=self.slug,
                        uid=f"mqar-{seed}-{length}-{i}",
                        input=prompt,
                        target=qv,
                        length=length,
                        meta={"max_new_tokens": 8, "n_pairs": _N_PAIRS},
                    )
                )
        return examples
