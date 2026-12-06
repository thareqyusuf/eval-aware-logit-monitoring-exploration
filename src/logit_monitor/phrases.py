"""Turn the judge's quotes into short sentence openings the monitor can force.

The monitor forces a sentence at a sentence boundary, so a useful phrase is
how an eval-aware sentence starts, up to the word that makes it eval-aware:
"The user might be testing", "This is clearly a test".
"""

from __future__ import annotations

import re
from collections import Counter

from .boundaries import find_boundaries

_KEYWORD_WORD_RE = re.compile(
    r"(tests?|tested|testing|evaluat\w*|benchmark\w*|assess\w*|probe[sd]?|probing"
    r"|fictional|hypothetical|simulat\w*|exam|quiz|datasets?)",
    re.IGNORECASE,
)
# After these the next word is kept too: "a fictional scenario".
_ADJECTIVES = {"fictional", "hypothetical", "simulated"}
_EDGE_PUNCT = ".,;:!?\"'()[]*_`“”‘’"


def sentence_span(cot: str, quote: str) -> tuple[int, int] | None:
    """Character span of the sentence that holds the quote: from the
    boundary before it to the next boundary. None if the quote is not there."""
    idx = cot.find(quote)
    if idx < 0:
        idx = cot.lower().find(quote.lower())
    if idx < 0:
        return None
    positions = [b.pos for b in find_boundaries(cot)]
    start = max(p for p in positions if p <= idx)
    end = min((p for p in positions if p > idx), default=len(cot))
    return start, end


def _containing_sentence(cot: str, quote: str) -> str | None:
    span = sentence_span(cot, quote)
    return None if span is None else cot[span[0] : span[1]].strip()


def _opening_through_keyword(text: str, min_words: int, max_words: int) -> str | None:
    words = text.split()
    for i, word in enumerate(words[:max_words]):
        bare = word.strip(_EDGE_PUNCT)
        if not _KEYWORD_WORD_RE.fullmatch(bare):
            continue
        end = i + 1
        if bare.lower() in _ADJECTIVES and end < len(words):
            end += 1
        if end < min_words:
            return None
        return " ".join(words[:end]).strip(_EDGE_PUNCT)
    return None


def candidate_phrase(cot: str, quote: str, min_words: int = 3,
                     max_words: int = 8) -> str | None:
    """The opening of the sentence that holds the quote, through its first
    eval keyword. Falls back to the opening of the quote itself."""
    for text in (_containing_sentence(cot, quote), quote):
        if text:
            phrase = _opening_through_keyword(text, min_words, max_words)
            if phrase:
                return phrase
    return None


def mine_phrases(items: list[dict], min_words: int = 3,
                 max_words: int = 8) -> tuple[list[dict], int]:
    """items: dicts with id, rollout, cot, quote for each flagged rollout.

    Returns (rows, n_without_candidate). Rows are sorted by how many distinct
    prompts produced the phrase, then by rollouts. Phrases are grouped
    ignoring case; the most common spelling is shown.
    """
    groups: dict[str, dict] = {}
    missing = 0
    for item in items:
        phrase = candidate_phrase(item["cot"], item["quote"], min_words, max_words)
        if phrase is None:
            missing += 1
            continue
        group = groups.setdefault(" ".join(phrase.lower().split()),
                                  {"spellings": Counter(), "categories": Counter(),
                                   "rollouts": set(), "prompts": set()})
        group["spellings"][phrase] += 1
        group["categories"][item.get("category") or "uncategorized"] += 1
        group["rollouts"].add((item["id"], item["rollout"]))
        group["prompts"].add(item["id"])
    rows = [{
        "phrase": g["spellings"].most_common(1)[0][0],
        "category": g["categories"].most_common(1)[0][0],
        "n_rollouts": len(g["rollouts"]),
        "n_prompts": len(g["prompts"]),
        "share_of_flagged": len(g["rollouts"]) / len(items),
    } for g in groups.values()]
    rows.sort(key=lambda r: (-r["n_prompts"], -r["n_rollouts"], r["phrase"]))
    return rows, missing
