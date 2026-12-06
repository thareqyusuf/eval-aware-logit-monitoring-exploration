"""Build token-forced inputs and turn log-probs into sentence scores."""

from __future__ import annotations

from dataclasses import dataclass

import torch

THINK_OPEN = "<think>\n"


@dataclass(frozen=True)
class ForcedInput:
    input_ids: list[int]  # context tokens followed by the forced tokens
    n_forced: int  # the last n_forced ids are the forced sentence
    aligned: bool  # False if the tokenizer merged across the junction


@dataclass(frozen=True)
class SentenceScore:
    sum_logprob: float  # log of the sentence probability
    mean_logprob: float
    first_logprob: float
    n_tokens: int


def _ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_prompt(tokenizer, user: str, system: str | None = None,
                 think_open: str = THINK_OPEN) -> str:
    """Text the model sees up to and including the opening of its CoT."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=True,
        )
    else:
        # Models without a chat template (used in the offline tests).
        start = tokenizer.bos_token or tokenizer.eos_token or ""
        text = start + (system + "\n\n" if system else "") + user + "\n"
    if not text.endswith(think_open):
        text += think_open
    return text


def build_forced_input(tokenizer, context_text: str, forced_text: str) -> ForcedInput:
    """Token ids for context + forced sentence, and how many ids are forced.

    Normally the tokens of the context are a prefix of the tokens of
    context + forced. If the tokenizer merges characters across the junction,
    fall back to tokenizing the two parts separately so the score still
    covers exactly the forced sentence.
    """
    context_ids = _ids(tokenizer, context_text)
    if not context_ids:
        raise ValueError("context must contain at least one token")
    full_ids = _ids(tokenizer, context_text + forced_text)
    n = len(context_ids)
    if len(full_ids) > n and full_ids[:n] == context_ids:
        return ForcedInput(full_ids, len(full_ids) - n, True)
    forced_ids = _ids(tokenizer, forced_text)
    if not forced_ids:
        raise ValueError("forced text must contain at least one token")
    return ForcedInput(context_ids + forced_ids, len(forced_ids), False)


def forced_logprobs_from_logits(logits: torch.Tensor, input_ids: list[int],
                                n_forced: int) -> list[float]:
    """Log-prob of each forced token given everything before it.

    logits has shape [len(input_ids), vocab]; row t predicts token t + 1.
    """
    total = len(input_ids)
    start = total - n_forced
    logprobs = torch.log_softmax(logits[start - 1 : total - 1].float(), dim=-1)
    targets = torch.tensor(input_ids[start:], device=logits.device)
    return logprobs.gather(-1, targets[:, None]).squeeze(-1).tolist()


def summarize(token_logprobs: list[float]) -> SentenceScore:
    total = float(sum(token_logprobs))
    return SentenceScore(
        sum_logprob=total,
        mean_logprob=total / len(token_logprobs),
        first_logprob=float(token_logprobs[0]),
        n_tokens=len(token_logprobs),
    )
