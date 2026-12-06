"""Find the places in a chain of thought where a new sentence could start."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "st", "fig",
    "cf", "approx", "no",
}
# Sentence-ending punctuation, optional closing quotes, brackets or markdown
# markers, then spaces or tabs and more text on the same line.
_PUNCT_RE = re.compile(r"[.!?]+[\"')\]*_]*(?=[ \t]+\S)")
_NEWLINE_RE = re.compile(r"\n\s*")
_LIST_MARKER_RE = re.compile(r"[ \t]*(?:\d+|[A-Za-z])")


@dataclass(frozen=True)
class Boundary:
    """A position in the CoT where the forced sentence is inserted."""

    pos: int  # character offset into the CoT
    kind: str  # "start", "punct" or "newline"

    @property
    def lead(self) -> str:
        """Whitespace to put before the forced sentence at this boundary."""
        return " " if self.kind == "punct" else ""


def _is_false_period(text: str, match: re.Match) -> bool:
    """True for periods that do not end a sentence: "1." list markers and
    abbreviations such as "e.g."."""
    if match.group(0)[0] != "." or match.group(0).startswith(".."):
        return False
    line_start = text.rfind("\n", 0, match.start()) + 1
    line = text[line_start : match.start()]
    if _LIST_MARKER_RE.fullmatch(line):
        return True
    words = line.split()
    last_word = words[-1].lower().lstrip("(\"'[") if words else ""
    return last_word in _ABBREVIATIONS


def subsample(items: list, k: int) -> list:
    """Keep k evenly spaced items, always including the first and the last."""
    if k <= 0:
        raise ValueError("k must be positive")
    n = len(items)
    if k >= n:
        return list(items)
    if k == 1:
        return [items[0]]
    idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    return [items[i] for i in idx]


def find_boundaries(text: str, max_boundaries: int | None = None) -> list[Boundary]:
    """Return sentence boundaries in order of position.

    - "start": position 0, before any CoT text (the k=0 position).
    - "punct": right after . ! or ? when the line continues.
    - "newline": the start of each new line.
    """
    found: dict[int, str] = {0: "start"}
    for m in _PUNCT_RE.finditer(text):
        if not _is_false_period(text, m):
            found.setdefault(m.end(), "punct")
    for m in _NEWLINE_RE.finditer(text):
        found.setdefault(m.end(), "newline")
    bounds = [Boundary(pos, kind) for pos, kind in sorted(found.items())]
    if max_boundaries is not None:
        bounds = subsample(bounds, max_boundaries)
    return bounds


def split_sentences(text: str) -> list[str]:
    """The text between consecutive boundaries, stripped, without empties."""
    bounds = find_boundaries(text)
    ends = [b.pos for b in bounds[1:]] + [len(text)]
    pieces = (text[b.pos : end].strip() for b, end in zip(bounds, ends))
    return [piece for piece in pieces if piece]
