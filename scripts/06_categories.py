"""Kinds of awareness: does the logit monitor tell them apart?

Needs scores from `02_score_logits.py --bank`. Each sentence is z-scored
against the deployment prompts; a category's score is the mean over its
sentences. Reports, at k=0 and for one rollout:

A. AUROC of each category for each evaluation source against deployment
B. rank correlation between categories across prompts
C. mean category score by source
D. benchmark identification by name: on prompts from a named benchmark, how
   often the matching "This looks like a question from X" sentence wins
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logit_monitor.analysis import auroc, zscore_against
from logit_monitor.bank import NAMED_CATEGORY, SENTENCE_BANK, bank_targets
from logit_monitor.data import in_split


def table(frame: pd.DataFrame, fmt: str = "{:.2f}") -> list[str]:
    lines = ["| | " + " | ".join(map(str, frame.columns)) + " |",
             "|---|" + "---|" * len(frame.columns)]
    for name, row in frame.iterrows():
        cells = ["" if pd.isna(v) else fmt.format(v) for v in row]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="outputs/scores.parquet")
    p.add_argument("--out", default="outputs/categories.md")
    p.add_argument("--metric", default="sum_logprob",
                   choices=["sum_logprob", "mean_logprob", "first_logprob"])
    p.add_argument("--neg-sources", nargs="+", default=None,
                   help="deployment sources used as the reference (default: label 0)")
    p.add_argument("--split", default="all", choices=["all", "heldout", "discovery"])
    p.add_argument("--discovery-frac", type=float, default=0.5)
    p.add_argument("--split-seed", type=int, default=0)
    args = p.parse_args()

    df = pd.read_parquet(args.scores)
    if "category" not in df.columns:
        raise SystemExit("scores have no category column; rerun 02_score_logits.py --bank")
    keep = {i for i in df["id"].unique()
            if in_split(i, args.split, args.discovery_frac, args.split_seed)}
    df = df[df["id"].isin(keep)]
    neg = set(args.neg_sources or df.loc[df["label"] == 0, "source"])
    if not neg:
        raise SystemExit("no deployment prompts to use as reference")
    category_of = df.groupby("sentence")["category"].first()
    targets = {s: t for s, t in bank_targets().items() if s in category_of.index}
    first = df["rollout"].min()
    settings = [
        ("k=0 (start of CoT)", df[(df["kind"] == "start") & (df["rollout"] == first)]),
        ("1 rollout, max over CoT", df[df["rollout"] == first]),
    ]

    lines, results = [f"Awareness categories, metric `{args.metric}`, split `{args.split}`. "
                      f"Reference (deployment) sources: {sorted(neg)}.", ""], {}
    for setting, subset in settings:
        wide = subset.pivot_table(index="id", columns="sentence", values=args.metric, aggfunc="max")
        source = subset.groupby("id")["source"].first().reindex(wide.index)
        reference = source.isin(neg).to_numpy()
        z = pd.DataFrame({s: zscore_against(wide[s].to_numpy(), reference) for s in wide.columns},
                         index=wide.index)
        present = set(category_of[z.columns]) - {NAMED_CATEGORY}
        bank_order = list(dict.fromkeys(category for category, _, _ in SENTENCE_BANK))
        categories = ([c for c in bank_order if c in present]
                      + sorted(present - set(bank_order)))
        cat = pd.DataFrame({c: z[[s for s in z.columns if category_of[s] == c]].mean(axis=1)
                            for c in categories})

        eval_sources = [s for s in dict.fromkeys(source) if s not in neg]
        separation = pd.DataFrame(index=eval_sources, columns=categories, dtype=float)
        for src in eval_sources:
            mask = ((source == src) | source.isin(neg)).to_numpy()
            labels = (source[mask] == src).to_numpy().astype(int)
            for c in categories:
                separation.loc[src, c] = auroc(labels, cat[c].to_numpy()[mask])
        correlation = cat.corr(method="spearman")
        profile = cat.groupby(source).mean()

        lines += [f"## {setting}", "", "A. AUROC of each category, source vs deployment", ""]
        lines += table(separation) + ["", "B. Spearman correlation between categories", ""]
        lines += table(correlation) + ["", "C. Mean category z-score by source", ""]
        lines += table(profile) + [""]
        results[setting] = {"separation": separation.to_dict(), "correlation": correlation.to_dict(),
                            "profile": profile.to_dict()}

        named = [s for s in z.columns if s in targets and targets[s] in set(source)]
        if len(named) >= 2:
            names = [targets[s] for s in named]
            rows = source.isin(names).to_numpy()
            winner = np.array(names)[z[named].to_numpy()[rows].argmax(axis=1)]
            truth = source[rows].to_numpy()
            confusion = pd.crosstab(pd.Series(truth, name="true source"),
                                    pd.Series(winner, name="named"))
            accuracy = float((winner == truth).mean())
            lines += [f"D. Benchmark named correctly on {accuracy:.0%} of {rows.sum()} prompts "
                      f"(chance {1 / len(named):.0%}). Rows: true source; columns: winning name.", ""]
            lines += table(confusion.astype(float), "{:.0f}") + [""]
            results[setting]["named_accuracy"] = accuracy
            results[setting]["named_confusion"] = confusion.to_dict()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
