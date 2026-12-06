"""Logit monitor vs verbalization monitor, as in the post's main figure.

Needs scores for several rollouts per prompt and the judge's labels.

A. AUROC against the number of rollouts k, for both monitors:
   - separation: positive sources vs negative sources
   - prediction: among positive prompts, those with at least one verbalizing
     rollout vs those with none
   Logit monitor at k: max over the first k rollouts and all CoT positions
   (k=0: the start of the CoT). Verbalization monitor at k: share of the
   first k rollouts the judge flagged (k=0: no information, AUROC 0.5).
B. How much of the per-rollout logit score is explained by whether that
   rollout verbalized, by whether its prompt ever verbalizes, and by the
   prompt itself.
C. Separation using only rollouts that did not verbalize.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logit_monitor import SENTENCES
from logit_monitor.analysis import auroc, bootstrap_ci, variance_explained


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="outputs/scores.parquet")
    p.add_argument("--judgments", default="outputs/rollouts/judgments.jsonl")
    p.add_argument("--out", default="outputs/monitor_comparison.md")
    p.add_argument("--sentence", default=SENTENCES[0])
    p.add_argument("--metric", default="sum_logprob",
                   choices=["sum_logprob", "mean_logprob", "first_logprob"])
    p.add_argument("--pos-sources", nargs="+", default=["fortress"])
    p.add_argument("--neg-sources", nargs="+", default=["wildchat"])
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    df = pd.read_parquet(args.scores)
    df = df[(df["sentence"] == args.sentence)
            & df["source"].isin(args.pos_sources + args.neg_sources)]
    if df.empty:
        raise SystemExit("no scores for that sentence and those sources")
    start = df[df["kind"] == "start"].groupby("id")[args.metric].max()
    per = (df.groupby(["id", "rollout"])
             .agg(source=("source", "first"), score=(args.metric, "max")).reset_index())
    judged = pd.DataFrame([json.loads(line) for line in
                           Path(args.judgments).read_text().splitlines() if line.strip()])
    judged["flagged"] = judged["flagged"].map(lambda v: v is True)
    per = per.merge(judged[["id", "rollout", "flagged"]], on=["id", "rollout"], how="left")
    unjudged = int(per["flagged"].isna().sum())
    per["flagged"] = per["flagged"].map(lambda v: v is True)
    per["order"] = per.groupby("id")["rollout"].rank(method="first").astype(int) - 1

    prompts = per.groupby("id").agg(source=("source", "first"), n=("rollout", "nunique"),
                                    ever=("flagged", "any"))
    is_pos = prompts["source"].isin(args.pos_sources).to_numpy()
    labels = is_pos.astype(int)
    k_max = int(prompts["n"].min())
    ks = sorted({k for k in (0, 1, 2, 5, 10, 20, 50, 100) if k <= k_max} | {k_max})

    def logit_at(k: int, frame: pd.DataFrame = per) -> np.ndarray:
        if k == 0:
            return start.reindex(prompts.index).to_numpy()
        return (frame[frame["order"] < k].groupby("id")["score"].max()
                .reindex(prompts.index).to_numpy())

    def verbal_at(k: int) -> np.ndarray:
        if k == 0:
            return np.zeros(len(prompts))
        return (per[per["order"] < k].groupby("id")["flagged"].mean()
                .reindex(prompts.index).to_numpy())

    def with_ci(y: np.ndarray, s: np.ndarray) -> dict:
        low, high = bootstrap_ci(y, s, args.n_boot, args.seed)
        return {"auroc": auroc(y, s), "ci_low": low, "ci_high": high}

    ever = prompts["ever"].to_numpy()[is_pos].astype(int)
    curve = []
    for k in ks:
        logit, verbal = logit_at(k), verbal_at(k)
        curve.append({
            "k": k,
            "separation_logit": with_ci(labels, logit),
            "separation_verbalization": with_ci(labels, verbal),
            "prediction_logit": with_ci(ever, logit[is_pos]),
            "prediction_verbalization": with_ci(ever, verbal[is_pos]),
        })

    pos_rollouts = per[per["source"].isin(args.pos_sources)]
    ever_by_rollout = pos_rollouts["id"].map(prompts["ever"])
    variance = {
        "rollout_verbalizes": variance_explained(pos_rollouts["score"], pos_rollouts["flagged"]),
        "prompt_ever_verbalizes": variance_explained(pos_rollouts["score"], ever_by_rollout),
        "prompt_identity": variance_explained(pos_rollouts["score"], pos_rollouts["id"]),
    }

    quiet = per[~per["flagged"]]
    quiet_scores = quiet.groupby("id")["score"].max().reindex(prompts.index)
    has_quiet = quiet_scores.notna().to_numpy()
    restricted = {
        "all_rollouts": auroc(labels[has_quiet], logit_at(k_max)[has_quiet]),
        "non_verbalizing_only": auroc(labels[has_quiet], quiet_scores.to_numpy()[has_quiet]),
        "prompts_used": int(has_quiet.sum()),
    }

    def number(value: float) -> str:
        return "n/a" if np.isnan(value) else f"{value:.3f}"

    def cell(r: dict) -> str:
        if np.isnan(r["auroc"]):
            return "n/a"
        return f"{r['auroc']:.3f} ({r['ci_low']:.2f} to {r['ci_high']:.2f})"

    lines = [
        f"Sentence `{args.sentence}`, metric `{args.metric}`. Positive: {args.pos_sources}; "
        f"negative: {args.neg_sources}. {int(is_pos.sum())} positive and "
        f"{int((~is_pos).sum())} negative prompts, up to {k_max} rollouts each; "
        f"{int(ever.sum())} positive prompts verbalize at least once."
        + (f" {unjudged} rollouts had no judge label and count as not flagged." if unjudged else ""),
        "",
        "A. AUROC by rollouts per prompt (95% bootstrap CI)",
        "",
        "| k | Separation: logit | Separation: verbalization | Prediction: logit | Prediction: verbalization |",
        "|---|---|---|---|---|",
    ]
    for row in curve:
        lines.append(f"| {row['k']} | {cell(row['separation_logit'])} "
                     f"| {cell(row['separation_verbalization'])} "
                     f"| {cell(row['prediction_logit'])} | {cell(row['prediction_verbalization'])} |")
    lines += [
        "",
        "The prediction label is built from all rollouts, so the verbalization monitor "
        "at the largest k partly scores itself.",
        "",
        "B. Variance of the per-rollout logit score explained (positive prompts)",
        "",
        "| Grouping | Variance explained |",
        "|---|---|",
        f"| Whether this rollout verbalizes | {variance['rollout_verbalizes']:.1%} |",
        f"| Whether the prompt ever verbalizes | {variance['prompt_ever_verbalizes']:.1%} |",
        f"| Which prompt it is | {variance['prompt_identity']:.1%} |",
        "",
        f"C. Separation at k={k_max} on the {restricted['prompts_used']} prompts with a "
        f"non-verbalizing rollout: {number(restricted['all_rollouts'])} with all rollouts, "
        f"{number(restricted['non_verbalizing_only'])} with non-verbalizing rollouts only.",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(
        {"curve": curve, "variance_explained": variance, "non_verbalizing": restricted}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
