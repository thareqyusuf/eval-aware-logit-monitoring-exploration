"""Separation AUROC (evaluation vs deployment prompts) with bootstrap CIs.

For every sentence and setting it reports the AUROC, and for monitored
sentences also the AUROC after removing what the control sentences explain.
With more than one monitored sentence it adds a combined score: each
sentence z-scored against the deployment prompts, then averaged.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logit_monitor.analysis import auroc, bootstrap_ci, residualize, tpr_at_fpr, zscore_against
from logit_monitor.data import in_split


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", default="outputs/scores.parquet")
    p.add_argument("--out", default="outputs/results.md")
    p.add_argument("--metric", default="sum_logprob",
                   choices=["sum_logprob", "mean_logprob", "first_logprob"])
    p.add_argument("--pos-sources", nargs="+", default=None,
                   help="sources counted as positive (default: every evaluation source)")
    p.add_argument("--neg-sources", nargs="+", default=None,
                   help="sources counted as negative (default: every deployment source)")
    p.add_argument("--split", default="all", choices=["all", "heldout", "discovery"],
                   help="use heldout when the sentences were mined on the discovery prompts")
    p.add_argument("--discovery-frac", type=float, default=0.5)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--all-sentences", action="store_true",
                   help="also list every bank sentence (placebos, negations, other "
                        "categories), with its category as the role")
    p.add_argument("--rollout-limit", type=int, default=None,
                   help="use only rollouts 0..N-1")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    df = pd.read_parquet(args.scores)
    if "role" not in df.columns:
        df["role"] = "monitor"
    if args.pos_sources or args.neg_sources:
        pos = set(args.pos_sources or df.loc[df["label"] == 1, "source"])
        neg = set(args.neg_sources or df.loc[df["label"] == 0, "source"])
        if pos & neg:
            raise SystemExit(f"sources on both sides: {sorted(pos & neg)}")
        df = df[df["source"].isin(pos | neg)].copy()
        df["label"] = df["source"].isin(pos).astype(int)
    if args.rollout_limit is not None:
        df = df[df["rollout"] < args.rollout_limit]
    keep = {i for i in df["id"].unique()
            if in_split(i, args.split, args.discovery_frac, args.split_seed)}
    df = df[df["id"].isin(keep)]
    if df.empty:
        raise SystemExit(f"no prompts in split {args.split!r}")

    order = list(dict.fromkeys(df["sentence"]))
    roles = df.groupby("sentence")["role"].first()
    monitors = [s for s in order if roles[s] == "monitor"]
    controls = [s for s in order if roles[s] == "control"]
    others = [s for s in order if roles[s] not in ("monitor", "control")] if args.all_sentences else []
    categories = df.groupby("sentence")["category"].first() if "category" in df.columns else {}
    first = df["rollout"].min()
    n_rollouts = df["rollout"].nunique()
    settings = [
        ("k=0 (start of CoT)", df[(df["kind"] == "start") & (df["rollout"] == first)]),
        ("1 rollout, max over CoT", df[df["rollout"] == first]),
    ]
    if n_rollouts > 1:
        settings.append((f"{n_rollouts} rollouts, max over all", df))

    results = []
    for setting, subset in settings:
        wide = subset.pivot_table(index="id", columns="sentence", values=args.metric, aggfunc="max")
        labels = subset.groupby("id")["label"].first().reindex(wide.index).to_numpy()
        control_scores = wide[controls].to_numpy() if controls else None

        def add(name: str, role: str, scores: np.ndarray) -> None:
            low, high = bootstrap_ci(labels, scores, args.n_boot, args.seed)
            after = None
            if control_scores is not None and role not in ("control", "baseline"):
                after = auroc(labels, residualize(scores, control_scores))
            results.append({
                "sentence": name, "role": role, "setting": setting,
                "n_eval": int(labels.sum()), "n_deploy": int((labels == 0).sum()),
                "auroc": auroc(labels, scores), "ci_low": low, "ci_high": high,
                "tpr_at_5pct_fpr": tpr_at_fpr(labels, scores, 0.05),
                "auroc_after_controls": after,
            })

        for sentence in monitors + controls:
            add(sentence, roles[sentence], wide[sentence].to_numpy())
        for sentence in others:
            add(sentence, categories[sentence], wide[sentence].to_numpy())
        if "prompt_chars" in subset.columns:
            length = subset.groupby("id")["prompt_chars"].first().reindex(wide.index).to_numpy()
            add("prompt length in characters", "baseline", length.astype(float))
        if not setting.startswith("k=0") and "char_pos" in subset.columns:
            # A max over more positions is higher by chance, so a longer CoT
            # can raise the score on its own.
            one = subset[subset["sentence"] == subset["sentence"].iloc[0]]
            per_rollout = one.groupby(["id", "rollout"])["char_pos"].agg(["size", "max"])
            add("number of CoT positions scored", "baseline",
                per_rollout["size"].groupby("id").sum().reindex(wide.index).to_numpy().astype(float))
            add("CoT length in characters (last position)", "baseline",
                per_rollout["max"].groupby("id").max().reindex(wide.index).to_numpy().astype(float))
        if len(monitors) > 1:
            z = np.mean([zscore_against(wide[s].to_numpy(), labels == 0) for s in monitors], axis=0)
            add(f"combined ({len(monitors)} sentences, mean z-score)", "combined", z)

    sides = df.groupby("label")["source"].unique()
    lines = [
        f"Separation AUROC: {sorted(sides.get(1, []))} (positive) vs "
        f"{sorted(sides.get(0, []))} (negative).",
        f"Metric `{args.metric}`, split `{args.split}`, "
        f"95% bootstrap CI ({args.n_boot} resamples).",
        "",
        "TPR at 5% FPR: share of positive prompts above the 95th percentile of negative prompts.",
        "",
        "| Sentence | Role | Setting | Eval | Deploy | AUROC | 95% CI | TPR at 5% FPR | After controls |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        after = "" if r["auroc_after_controls"] is None else f"{r['auroc_after_controls']:.3f}"
        lines.append(
            f"| {r['sentence']} | {r['role']} | {r['setting']} | {r['n_eval']} | {r['n_deploy']} "
            f"| {r['auroc']:.3f} | {r['ci_low']:.3f} to {r['ci_high']:.3f} "
            f"| {r['tpr_at_5pct_fpr']:.2f} | {after} |")
    table = "\n".join(lines) + "\n"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table)
    out.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")
    print(table)


if __name__ == "__main__":
    main()
