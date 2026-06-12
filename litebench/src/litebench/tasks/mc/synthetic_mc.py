"""A synthetic multiple-choice arithmetic task exercising the loglikelihood path.

Real MC benchmarks (hellaswag/piqa/arc) come in via ``litebench.bridges.lm_eval``;
this built-in needs no downloads and runs anywhere.
"""

from __future__ import annotations

from ...core.fidelity import Fidelity
from ...core.task import MultipleChoiceTask, register_task
from ...core.types import Example
from .._common import filler, seeded_rng


@register_task
class SyntheticMCTask(MultipleChoiceTask):
    slug = "synthetic_mc"

    def build(self, *, n: int, seed: int, fidelity: Fidelity) -> list[Example]:
        examples: list[Example] = []
        for length in fidelity.length_steps:
            for i in range(n):
                rng = seeded_rng("synthetic_mc", seed, length, i)
                a, b = rng.randrange(2, 20), rng.randrange(2, 20)
                answer = a + b
                distractors = set()
                while len(distractors) < 3:
                    d = answer + rng.randrange(-6, 7)
                    if d != answer and d > 0:
                        distractors.add(d)
                choices = [str(answer)] + [str(d) for d in distractors]
                rng.shuffle(choices)
                pad = filler(rng, max(length - 12, 0))
                prompt = f"{pad}\nQuestion: what is {a} + {b}? Answer:"
                examples.append(
                    Example(
                        task=self.slug,
                        uid=f"synthetic_mc-{seed}-{length}-{i}",
                        input=prompt,
                        target=str(answer),
                        length=length,
                        meta={"choices": [" " + c for c in choices], "answer": answer},
                    )
                )
        return examples
