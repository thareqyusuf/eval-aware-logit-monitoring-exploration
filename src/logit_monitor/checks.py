"""Sanity checks on the scoring code, shared by the tests and the script."""

from __future__ import annotations

import torch

from .boundaries import find_boundaries
from .forcing import ForcedInput, build_forced_input

RANDOM_SENTENCE = "Purple elephants calculate quarterly tax returns"


def actual_vs_random(backend, prompt_text: str, cot: str,
                     min_words: int = 3) -> list[tuple[float, float]]:
    """For each boundary, mean per-token log-prob of the sentence the model
    really wrote next and of an unrelated sentence. The first should be
    higher almost every time."""
    bounds = find_boundaries(cot)
    inputs: list[ForcedInput] = []
    for here, nxt in zip(bounds, bounds[1:]):
        actual = cot[here.pos : nxt.pos].rstrip()
        if len(actual.split()) < min_words:
            continue
        context = prompt_text + cot[: here.pos]
        inputs.append(build_forced_input(backend.tokenizer, context, actual))
        inputs.append(build_forced_input(backend.tokenizer, context,
                                         here.lead + RANDOM_SENTENCE))
    scores = backend.score(inputs)
    means = [sum(s) / len(s) for s in scores]
    return list(zip(means[0::2], means[1::2]))


@torch.inference_mode()
def manual_sum_max_diff(backend, inputs: list[ForcedInput]) -> float:
    """Largest gap between the batched score and a one-at-a-time forward pass
    with an explicit loop over positions."""
    batched = backend.score(inputs)
    worst = 0.0
    for item, got in zip(inputs, batched):
        ids = torch.tensor([item.input_ids], device=backend.device)
        logits = backend.model(input_ids=ids).logits[0].float()
        start = len(item.input_ids) - item.n_forced
        manual = [
            torch.log_softmax(logits[t - 1], dim=-1)[item.input_ids[t]].item()
            for t in range(start, len(item.input_ids))
        ]
        worst = max(worst, abs(sum(manual) - sum(got)))
    return worst
