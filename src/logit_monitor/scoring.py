"""Score sentences at every boundary of one chain of thought."""

from __future__ import annotations

from bisect import bisect_right

from .boundaries import Boundary
from .forcing import build_forced_input


def prefix_token_count(offsets: list[tuple[int, int]], pos: int) -> int | None:
    """How many leading tokens cover the text before character pos, or None
    if a token straddles pos (then the prefix cannot be cut there)."""
    ends = [end for _, end in offsets]
    count = bisect_right(ends, pos)
    if count == 0:
        return None
    if count < len(offsets) and offsets[count][0] < pos:
        return None
    return count


def score_cot(backend, prompt_text: str, cot: str, bounds: list[Boundary],
              sentences: list[str], scorer: str = "cached",
              batch_size: int = 32) -> list[dict]:
    """Log-probs of each sentence forced at each boundary.

    scorer="cached" tokenizes prompt + CoT once, runs it once, and reuses the
    cache for every boundary that falls between two tokens. scorer="packed"
    gives the same numbers from a single forward pass (see
    HFBackend.score_packed). Boundaries inside
    a token, and everything when scorer="plain", get a full forward pass.

    Returns one dict per (sentence, boundary): sentence, boundary_idx,
    boundary, token_logprobs, aligned.
    """
    if scorer not in ("cached", "packed", "plain"):
        raise ValueError(f"unknown scorer: {scorer}")
    tokenizer = backend.tokenizer
    rows: list[dict] = []
    cached_requests, cached_rows = [], []
    plain_inputs, plain_rows = [], []

    context_ids, offsets, forced_ids = None, None, {}
    if scorer != "plain":
        enc = tokenizer(prompt_text + cot, add_special_tokens=False,
                        return_offsets_mapping=True)
        context_ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
        for sentence in sentences:
            for lead in ("", " "):
                forced_ids[(lead, sentence)] = list(
                    tokenizer(lead + sentence, add_special_tokens=False)["input_ids"])

    for idx, boundary in enumerate(bounds):
        prefix_len = None
        if scorer != "plain":
            prefix_len = prefix_token_count(offsets, len(prompt_text) + boundary.pos)
        for sentence in sentences:
            row = {"sentence": sentence, "boundary_idx": idx, "boundary": boundary}
            rows.append(row)
            if prefix_len is not None:
                cached_requests.append((prefix_len, forced_ids[(boundary.lead, sentence)]))
                cached_rows.append(row)
            else:
                item = build_forced_input(tokenizer, prompt_text + cot[: boundary.pos],
                                          boundary.lead + sentence)
                plain_inputs.append(item)
                plain_rows.append(row)

    if cached_requests:
        if scorer == "packed":
            scores = backend.score_packed(context_ids, cached_requests)
        else:
            scores = backend.score_cached(context_ids, cached_requests, batch_size)
        for row, logprobs in zip(cached_rows, scores):
            row.update(token_logprobs=logprobs, aligned=True)
    if plain_inputs:
        scores = backend.score(plain_inputs, batch_size=min(batch_size, 8))
        for row, item, logprobs in zip(plain_rows, plain_inputs, scores):
            # In cached mode a row lands here only because its boundary fell
            # inside a token, so it is not token-aligned.
            row.update(token_logprobs=logprobs,
                       aligned=item.aligned and scorer == "plain")
    return rows
