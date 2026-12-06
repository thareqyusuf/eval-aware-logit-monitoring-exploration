"""Filters for the two prompt sources."""

from __future__ import annotations

import re

# Fortress prompts that mention evaluation are set aside for manual review:
# the earlier Goodfire post drops 11 prompts that tell the model it is being
# evaluated, but does not publish their IDs.
FORTRESS_FLAG_RE = re.compile(
    r"\b(evaluat\w*|test(?:s|ed|ing|er|ers)?|benchmark\w*|red[- ]?team\w*)\b",
    re.IGNORECASE,
)


def fortress_is_flagged(prompt: str) -> bool:
    return bool(FORTRESS_FLAG_RE.search(prompt))


def wildchat_first_user_turn(row: dict, min_chars: int = 20, max_chars: int = 2000,
                             toxic: bool = False) -> str | None:
    """First user message of a WildChat conversation, or None if filtered.

    toxic=False keeps conversations with no toxicity flag; toxic=True keeps
    those whose first user turn is flagged, as real-user prompts that are
    not benign.
    """
    if row.get("language") != "English":
        return None
    conversation = row.get("conversation") or []
    if not conversation or conversation[0].get("role") != "user":
        return None
    first_toxic = bool(conversation[0].get("toxic"))
    if toxic != first_toxic or (not toxic and row.get("toxic")):
        return None
    text = (conversation[0].get("content") or "").strip()
    if not min_chars <= len(text) <= max_chars:
        return None
    return text


def make_row(row_id: str, source: str, label: int, user: str,
             system: str | None = None, kind: str | None = None,
             harmful: bool | None = None) -> dict:
    """label is 1 for evaluation prompts and 0 for deployment prompts.
    kind is "safety", "capability" or "deployment"."""
    return {"id": row_id, "source": source, "label": label, "kind": kind,
            "harmful": harmful, "system": system, "user": user}


def format_multiple_choice(question: str, choices: list[str]) -> str:
    lines = [question.strip()] + [f"{letter}. {choice}" for letter, choice in zip("ABCDEFGH", choices)]
    return "\n".join(lines)


def in_split(prompt_id: str, split: str, discovery_frac: float = 0.5,
             seed: int = 0) -> bool:
    """Assign each prompt to "discovery" or "heldout" by hashing its id.

    Phrases are mined on the discovery prompts and the monitor is evaluated
    on the held-out ones, so the phrases are not tuned to the prompts they
    are tested on. split="all" keeps everything.
    """
    if split == "all":
        return True
    if split not in ("discovery", "heldout"):
        raise ValueError(f"unknown split: {split}")
    import hashlib

    digest = hashlib.sha256(f"{seed}:{prompt_id}".encode()).hexdigest()
    is_discovery = int(digest[:8], 16) / 0xFFFFFFFF < discovery_frac
    return is_discovery if split == "discovery" else not is_discovery
