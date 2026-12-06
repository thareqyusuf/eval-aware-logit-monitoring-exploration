"""Logit monitor: score each sentence at every CoT boundary.

Scores the monitored sentences (role "monitor") and the control sentences
(role "control"). --sentences-file adds phrases mined by 05_mine_phrases.py.
--bank adds the whole awareness sentence bank (role "bank") for
06_categories.py.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from logit_monitor import CONTROL_SENTENCES, SENTENCES
from logit_monitor.backends import HFBackend
from logit_monitor.bank import CONTROL_CATEGORY, SENTENCE_BANK, bank_categories
from logit_monitor.boundaries import find_boundaries
from logit_monitor.forcing import summarize
from logit_monitor.scoring import score_cot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--rollouts", default="outputs/rollouts/rollouts.jsonl")
    p.add_argument("--out", default="outputs/scores.parquet")
    p.add_argument("--sentences", nargs="*", default=SENTENCES)
    p.add_argument("--sentences-file", default=None,
                   help="JSON written by 05_mine_phrases.py; its sentences are added")
    p.add_argument("--controls", nargs="*", default=CONTROL_SENTENCES)
    p.add_argument("--bank", action="store_true",
                   help="also score every sentence in the awareness bank")
    p.add_argument("--scorer", choices=["cached", "packed", "plain"], default="cached",
                   help="cached reuses one forward pass per rollout; plain is the slow reference")
    p.add_argument("--max-boundaries", type=int, default=60)
    p.add_argument("--rollout-limit", type=int, default=None,
                   help="score only rollouts 0..N-1 of each prompt")
    p.add_argument("--sources", nargs="+", default=None, help="score only these sources")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--bank-rollout-limit", type=int, default=None,
                   help="score bank-only sentences on rollouts 0..N-1 only")
    p.add_argument("--bank-keep-categories", nargs="*", default=[],
                   help="bank categories that are scored on every rollout anyway")
    p.add_argument("--checkpoint-every", type=int, default=0,
                   help="also write what is scored so far every N rollouts")
    args = p.parse_args()

    known = bank_categories()
    monitors = list(args.sentences)
    if args.sentences_file:
        monitors += json.loads(Path(args.sentences_file).read_text())["sentences"]
    info = {s: ("monitor", known.get(s, "mined")) for s in dict.fromkeys(monitors)}
    for sentence in args.controls:
        info.setdefault(sentence, ("control", CONTROL_CATEGORY))
    if args.bank:
        for category, sentence, _ in SENTENCE_BANK:
            info.setdefault(sentence, ("bank", category))
    if not info:
        p.error("no sentences to score")

    rollouts = [json.loads(line) for line in Path(args.rollouts).read_text().splitlines() if line.strip()]
    if args.rollout_limit is not None:
        rollouts = [r for r in rollouts if r["rollout"] < args.rollout_limit]
    if args.sources:
        rollouts = [r for r in rollouts if r["source"] in args.sources]
    if not rollouts:
        raise SystemExit("no rollouts selected")
    backend = HFBackend(args.model)
    records = []
    started = time.monotonic()
    for n, r in enumerate(rollouts):
        bounds = find_boundaries(r["cot"], args.max_boundaries)
        wanted = list(info)
        if args.bank_rollout_limit is not None and r["rollout"] >= args.bank_rollout_limit:
            wanted = [s for s, (role, category) in info.items()
                      if role != "bank" or category in args.bank_keep_categories]
        scored = score_cot(backend, r["prompt_text"], r["cot"], bounds, wanted,
                           scorer=args.scorer, batch_size=args.batch_size)
        for row in scored:
            s = summarize(row["token_logprobs"])
            role, category = info[row["sentence"]]
            records.append({
                "id": r["id"], "source": r["source"], "label": r["label"],
                "rollout": r["rollout"], "sentence": row["sentence"],
                "role": role, "category": category,
                "boundary_idx": row["boundary_idx"], "char_pos": row["boundary"].pos,
                "kind": row["boundary"].kind, "n_tokens": s.n_tokens,
                "sum_logprob": s.sum_logprob, "mean_logprob": s.mean_logprob,
                "first_logprob": s.first_logprob, "aligned": row["aligned"],
                "prompt_chars": len(r["prompt_text"]),
            })
        if args.checkpoint_every and (n + 1) % args.checkpoint_every == 0:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame.from_records(records).to_parquet(args.out, index=False)
        elapsed = time.monotonic() - started
        remaining = elapsed / (n + 1) * (len(rollouts) - n - 1)
        print(f"[{n + 1}/{len(rollouts)}] {r['id']} rollout {r['rollout']}: "
              f"{len(bounds)} boundaries, about {remaining / 60:.0f} min left", flush=True)

    df = pd.DataFrame.from_records(records)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    roles = pd.Series([role for role, _ in info.values()]).value_counts().to_dict()
    print(f"wrote {out}: {len(df)} rows, sentences by role {roles}, "
          f"{int((~df['aligned']).sum())} rows not token-aligned")


if __name__ == "__main__":
    main()
