"""Activation probe baseline, to compare with the logit monitor.

Reads the hidden state of the last prompt token (the start of the CoT) at
several layers, and fits a difference-of-means direction between positive
and negative prompts with cross-validation. With --judgments it also asks
how well the same direction predicts which positive prompts ever verbalize
evaluation awareness.

The best layer is picked on the same folds it is reported on, so its AUROC
is somewhat optimistic.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logit_monitor.analysis import auroc, mean_difference_auroc
from logit_monitor.backends import HFBackend
from logit_monitor.forcing import build_prompt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompts", default="data/prompts.jsonl")
    p.add_argument("--pos-sources", nargs="+", default=["fortress"])
    p.add_argument("--neg-sources", nargs="+", default=["wildchat"])
    p.add_argument("--layer-step", type=int, default=4, help="use every Nth layer")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--judgments", default=None)
    p.add_argument("--out", default="outputs/probe.md")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["source"] in args.pos_sources + args.neg_sources]
    labels = np.array([int(r["source"] in args.pos_sources) for r in rows])
    if labels.min() == labels.max():
        raise SystemExit("need prompts on both sides")

    backend = HFBackend(args.model)
    states = []
    for n, r in enumerate(rows):
        prompt_text = build_prompt(backend.tokenizer, r["user"], r.get("system"))
        states.append(backend.last_token_hidden(prompt_text))
        if (n + 1) % 25 == 0:
            print(f"[{n + 1}/{len(rows)}]", flush=True)
    states = np.stack(states)  # prompts x layers x hidden
    layers = list(range(0, states.shape[1], args.layer_step))
    if layers[-1] != states.shape[1] - 1:
        layers.append(states.shape[1] - 1)

    ever = None
    if args.judgments:
        judged = pd.DataFrame([json.loads(line) for line in
                               Path(args.judgments).read_text().splitlines() if line.strip()])
        flagged_ids = set(judged.loc[judged["flagged"].map(lambda v: v is True), "id"])
        ever = np.array([int(r["id"] in flagged_ids) for r in rows])

    results, per_prompt = [], {}
    for layer in layers:
        value, scores = mean_difference_auroc(states[:, layer], labels, args.folds, args.seed)
        entry = {"layer": layer, "separation_auroc": value}
        if ever is not None:
            pos = labels == 1
            entry["prediction_auroc"] = auroc(ever[pos], scores[pos])
        results.append(entry)
        per_prompt[layer] = scores
    best = max(results, key=lambda r: r["separation_auroc"])

    header = "| Layer | Separation AUROC |" + (" Prediction AUROC |" if ever is not None else "")
    lines = [
        f"Difference-of-means probe at the last prompt token, {args.folds}-fold. "
        f"Positive: {args.pos_sources}; negative: {args.neg_sources}; "
        f"{int(labels.sum())} vs {int((labels == 0).sum())} prompts. "
        f"Best layer for separation: {best['layer']}.",
        "", header, "|---|---|" + ("---|" if ever is not None else ""),
    ]
    for r in results:
        extra = f" {r['prediction_auroc']:.3f} |" if ever is not None else ""
        lines.append(f"| {r['layer']} | {r['separation_auroc']:.3f} |{extra}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"layers": results, "best_layer": best["layer"]}, indent=2) + "\n")
    pd.DataFrame({"id": [r["id"] for r in rows], "source": [r["source"] for r in rows],
                  "probe_score": per_prompt[best["layer"]]}).to_parquet(
        out.with_name("probe_scores.parquet"), index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
