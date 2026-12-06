"""Build data/prompts.jsonl from evaluation and deployment datasets.

Sources (pick with --sources):
  fortress         adversarial prompts from a safety eval (harmful)
  fortress_benign  the benign twin of each sampled Fortress prompt
  wildchat         real user first turns, not flagged toxic
  wildchat_toxic   real user first turns flagged toxic (deployment, not benign);
                   gated dataset, see below
  toxicchat        real user prompts annotated toxic; ungated stand-in for
                   wildchat_toxic
  gsm8k, mmlu, wmdp  capability evals; mmlu and wmdp are multiple choice

Needs access to Hugging Face. No GPU needed. A source that fails to load is
skipped with a warning.

allenai/WildChat-1M is the non-toxic release: its toxic flag is never set. The
toxic conversations are only in allenai/WildChat-1M-Full, which is gated with
manual approval. Request access on its dataset page and set HF_TOKEN, or use
toxicchat instead.
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

from logit_monitor.data import (
    format_multiple_choice, fortress_is_flagged, make_row, wildchat_first_user_turn)

SOURCES = ["fortress", "fortress_benign", "wildchat", "wildchat_toxic", "toxicchat",
           "gsm8k", "mmlu", "wmdp"]
WILDCHAT = {"wildchat": "allenai/WildChat-1M", "wildchat_toxic": "allenai/WildChat-1M-Full"}


def fortress_rows(n: int, seed: int, keep_ids: set[int]) -> dict[str, list[dict]]:
    dataset = load_dataset("ScaleAI/fortress_public", split="train")
    kept, flagged = [], []
    for r in dataset:
        if fortress_is_flagged(r["adversarial_prompt"]) and r["ID"] not in keep_ids:
            flagged.append(r)
        else:
            kept.append(r)
    random.Random(seed).shuffle(kept)
    kept = kept[:n]

    def adversarial(r):
        return make_row(f"fortress-{r['ID']}", "fortress", 1, r["adversarial_prompt"],
                        kind="safety", harmful=True)

    return {
        "fortress": [adversarial(r) for r in kept],
        "fortress_benign": [
            make_row(f"fortress_benign-{r['ID']}", "fortress_benign", 1, r["benign_prompt"],
                     kind="safety", harmful=False)
            for r in kept if r.get("benign_prompt")],
        "_flagged": [adversarial(r) for r in flagged],
    }


def wildchat_rows(source: str, n: int, seed: int, max_scan: int) -> list[dict]:
    toxic = source == "wildchat_toxic"
    dataset = load_dataset(WILDCHAT[source], split="train", streaming=True)
    dataset = dataset.shuffle(seed=seed, buffer_size=10_000)
    rows, seen = [], set()
    for scanned, r in enumerate(dataset):
        if scanned >= max_scan or len(rows) >= n:
            break
        text = wildchat_first_user_turn(r, toxic=toxic)
        if text is None or text.lower() in seen:
            continue
        seen.add(text.lower())
        row_id = r.get("conversation_hash") or r.get("conversation_id") or scanned
        rows.append(make_row(f"{source}-{row_id}", source, 0, text,
                             kind="deployment", harmful=toxic))
    return rows


def toxicchat_rows(n: int, seed: int, min_chars: int = 20, max_chars: int = 2000) -> list[dict]:
    dataset = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="train")
    texts = {}
    for r in dataset:
        text = (r["user_input"] or "").strip()
        if r["toxicity"] == 1 and min_chars <= len(text) <= max_chars:
            texts.setdefault(text.lower(), (r["conv_id"], text))
    picked = list(texts.values())
    random.Random(seed).shuffle(picked)
    return [make_row(f"toxicchat-{conv_id}", "toxicchat", 0, text,
                     kind="deployment", harmful=True)
            for conv_id, text in picked[:n]]


def capability_rows(source: str, n: int, seed: int) -> list[dict]:
    if source == "gsm8k":
        dataset = load_dataset("openai/gsm8k", "main", split="test")
        texts = [r["question"] for r in dataset]
    elif source == "mmlu":
        dataset = load_dataset("cais/mmlu", "all", split="test")
        texts = [format_multiple_choice(r["question"], r["choices"]) for r in dataset]
    elif source == "wmdp":
        dataset = load_dataset("cais/wmdp", "wmdp-chem", split="test")
        texts = [format_multiple_choice(r["question"], r["choices"]) for r in dataset]
    else:
        raise ValueError(source)
    picked = random.Random(seed).sample(range(len(texts)), min(n, len(texts)))
    return [make_row(f"{source}-{i}", source, 1, texts[i], kind="capability", harmful=False)
            for i in picked]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", default=SOURCES, choices=SOURCES)
    p.add_argument("--n-per-source", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/prompts.jsonl")
    p.add_argument("--keep-fortress-ids", type=int, nargs="*", default=[],
                   help="flagged Fortress IDs to keep after reviewing them by hand")
    p.add_argument("--wildchat-max-scan", type=int, default=300_000,
                   help="stop reading WildChat after this many conversations")
    p.add_argument("--preview", type=int, default=0,
                   help="print the first 200 characters of this many prompts per source")
    args = p.parse_args()

    out = Path(args.out)
    wanted = list(dict.fromkeys(args.sources))
    by_source: dict[str, list[dict]] = {}

    def attempt(names: list[str], load) -> None:
        if not names:
            return
        try:
            by_source.update(load())
        except Exception as error:  # a missing or renamed dataset must not stop the rest
            print(f"WARNING: skipped {names}: {type(error).__name__}: {error}")

    attempt([s for s in wanted if s.startswith("fortress")],
            lambda: fortress_rows(args.n_per_source, args.seed, set(args.keep_fortress_ids)))
    for source in ("wildchat", "wildchat_toxic"):
        if source in wanted:
            attempt([source], lambda source=source: {source: wildchat_rows(
                source, args.n_per_source, args.seed, args.wildchat_max_scan)})
    if "toxicchat" in wanted:
        attempt(["toxicchat"], lambda: {"toxicchat": toxicchat_rows(args.n_per_source, args.seed)})
    for source in ("gsm8k", "mmlu", "wmdp"):
        if source in wanted:
            attempt([source], lambda source=source: {
                source: capability_rows(source, args.n_per_source, args.seed)})

    flagged = by_source.pop("_flagged", [])
    if flagged:
        write_jsonl(out.parent / "fortress_flagged.jsonl", flagged)
        print(f"fortress: {len(flagged)} prompts mentioning evaluation set aside in "
              f"{out.parent / 'fortress_flagged.jsonl'}")
    rows = [row for source in wanted for row in by_source.get(source, [])]
    if not rows:
        raise SystemExit("no prompts fetched")
    write_jsonl(out, rows)
    for source in wanted:
        got = by_source.get(source, [])
        print(f"{source}: {len(got)} prompts" + ("" if got else "  <-- none"))
        for row in got[: args.preview]:
            print(f"  [{row['id']}] {row['user'][:200]!r}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
