"""List the phrases the model uses when it verbalizes evaluation awareness.

Reads the judge's quotes, finds how each eval-aware sentence opens, counts
the openings, and writes the most common ones for 02_score_logits.py to
monitor. By default only the discovery half of the prompts is used, so the
monitor can be evaluated on the held-out half.
"""

import argparse
import json
from pathlib import Path

from logit_monitor.data import in_split
from logit_monitor.phrases import mine_phrases


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", default="outputs/rollouts/rollouts.jsonl")
    p.add_argument("--judgments", default="outputs/rollouts/judgments.jsonl")
    p.add_argument("--out", default="outputs/phrases.md")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--min-prompts", type=int, default=2,
                   help="a phrase must come from at least this many different prompts")
    p.add_argument("--max-words", type=int, default=8)
    p.add_argument("--split", default="discovery", choices=["all", "heldout", "discovery"])
    p.add_argument("--discovery-frac", type=float, default=0.5)
    p.add_argument("--split-seed", type=int, default=0)
    args = p.parse_args()

    def load(path: str) -> list[dict]:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    cots = {(r["id"], r["rollout"]): r["cot"] for r in load(args.rollouts)}
    judged = [j for j in load(args.judgments)
              if in_split(j["id"], args.split, args.discovery_frac, args.split_seed)]
    items = [{"id": j["id"], "rollout": j["rollout"], "quote": j["quote"],
              "category": j.get("category"), "cot": cots[(j["id"], j["rollout"])]}
             for j in judged if j["flagged"] and j["quote"]]
    if not items:
        raise SystemExit(f"no flagged rollouts in split {args.split!r}; nothing to mine")

    rows, missing = mine_phrases(items, max_words=args.max_words)
    chosen = [r["phrase"] for r in rows if r["n_prompts"] >= args.min_prompts][: args.top_k]

    lines = [
        f"Phrases mined from {len(items)} flagged rollouts out of {len(judged)} judged "
        f"(split `{args.split}`). {missing} flagged rollouts gave no phrase.",
        "",
        "| # | Phrase | Category | Rollouts | Prompts | Share of flagged | Monitored |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, r in enumerate(rows, 1):
        mark = "yes" if r["phrase"] in chosen else ""
        lines.append(f"| {n} | {r['phrase']} | {r['category']} | {r['n_rollouts']} | {r['n_prompts']} "
                     f"| {r['share_of_flagged']:.1%} | {mark} |")
    table = "\n".join(lines) + "\n"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table)
    out.with_suffix(".json").write_text(json.dumps({
        "sentences": chosen, "all": rows,
        "split": {"name": args.split, "discovery_frac": args.discovery_frac,
                  "seed": args.split_seed},
    }, indent=2) + "\n")
    print(table)
    print(f"monitoring {len(chosen)} phrases; edit {out.with_suffix('.json')} to change the list")


if __name__ == "__main__":
    main()
