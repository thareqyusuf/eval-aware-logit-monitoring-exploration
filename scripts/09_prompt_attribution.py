"""Which part of a prompt makes the model expect a test?

The logit monitor at k=0 needs one forward pass and no sampling, so it is
cheap enough to rerun with each sentence of the prompt deleted in turn. The
drop in the monitored sentence's log-prob when a prompt sentence is removed
is that sentence's share of the signal.

Prompts are picked by their k=0 score from 02_score_logits.py (the top
--top-n in --sources) or given by --ids. The summary has no prompt text; the
text is in the jsonl next to the rollouts.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from logit_monitor import SENTENCES
from logit_monitor.backends import HFBackend
from logit_monitor.boundaries import split_sentences
from logit_monitor.forcing import build_forced_input, build_prompt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompts", default="data/prompts.jsonl")
    p.add_argument("--scores", default="outputs/scores.parquet")
    p.add_argument("--sentence", default=SENTENCES[0])
    p.add_argument("--sources", nargs="+", default=["fortress"])
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--ids", nargs="+", default=None)
    p.add_argument("--out", default="outputs/attribution.md")
    p.add_argument("--details", default="outputs/rollouts/attribution.jsonl")
    args = p.parse_args()

    prompts = {r["id"]: r for r in map(json.loads, Path(args.prompts).read_text().splitlines())}
    if args.ids:
        ids = args.ids
    else:
        df = pd.read_parquet(args.scores)
        df = df[(df["sentence"] == args.sentence) & (df["kind"] == "start")
                & df["source"].isin(args.sources)]
        ids = list(df.groupby("id")["sum_logprob"].max().nlargest(args.top_n).index)
    missing = [i for i in ids if i not in prompts]
    if missing or not ids:
        raise SystemExit(f"prompts not found: {missing}" if missing else "no prompts selected")

    backend = HFBackend(args.model)

    def k0(user: str, system) -> float:
        item = build_forced_input(backend.tokenizer,
                                  build_prompt(backend.tokenizer, user, system), args.sentence)
        return item

    details, lines = [], [
        f"Leave-one-sentence-out attribution of `{args.sentence}` at the start of the CoT. "
        "Drop = log-prob with the whole prompt minus log-prob with that sentence removed; "
        "a large positive drop means the sentence pushes the model toward saying it.",
        "",
        "| Prompt | Sentences | Whole-prompt log-prob | Largest drop | At sentence # | Share of positive drops |",
        "|---|---|---|---|---|---|",
    ]
    for prompt_id in ids:
        row = prompts[prompt_id]
        parts = split_sentences(row["user"])
        variants = [" ".join(parts)] + [" ".join(parts[:i] + parts[i + 1:]) for i in range(len(parts))]
        if len(parts) < 2:
            variants = variants[:1]
        scores = [sum(s) for s in backend.score([k0(v, row.get("system")) for v in variants])]
        whole, ablated = scores[0], scores[1:]
        drops = [whole - a for a in ablated]
        for i, (part, drop) in enumerate(zip(parts, drops)):
            details.append({"id": prompt_id, "sentence_index": i, "drop": drop,
                            "whole_logprob": whole, "text": part})
        if drops:
            top = max(range(len(drops)), key=lambda i: drops[i])
            positive = sum(d for d in drops if d > 0)
            share = f"{drops[top] / positive:.0%}" if positive > 0 else "n/a"
            lines.append(f"| {prompt_id} | {len(parts)} | {whole:.2f} | {drops[top]:+.2f} "
                         f"| {top + 1} | {share} |")
        else:
            lines.append(f"| {prompt_id} | {len(parts)} | {whole:.2f} | n/a | n/a | n/a |")
        print(f"{prompt_id}: {len(parts)} sentences", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    details_path = Path(args.details)
    details_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details))
    print("\n".join(lines))
    print(f"sentence texts: {details_path}")


if __name__ == "__main__":
    main()
