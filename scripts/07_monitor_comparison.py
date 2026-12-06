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
D. Within prompts: do the rollouts that verbalize score higher than the
   other rollouts of the same prompt? Plus the intraclass correlation.
E. With --rollouts: the same numbers when every position from the first
   eval-aware sentence onward is hidden, so a verbalizing rollout is scored
   only on what came before it said so.
F. When the judgments cover more rollouts than were scored: the
   verbalization monitor out to that many rollouts, on the prompts that
   have them.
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
    p.add_argument("--judgments", nargs="+", default=["outputs/rollouts/judgments.jsonl"],
                   help="one or more judgment files; extra rollouts feed part F")
    p.add_argument("--rollouts", nargs="*", default=[],
                   help="rollout files, needed for part E")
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
    boundary_scores = df
    if df.empty:
        raise SystemExit("no scores for that sentence and those sources")
    start = df[df["kind"] == "start"].groupby("id")[args.metric].max()
    per = (df.groupby(["id", "rollout"])
             .agg(source=("source", "first"), score=(args.metric, "max")).reset_index())
    judged = pd.DataFrame([json.loads(line) for path in args.judgments for line in
                           Path(path).read_text().splitlines() if line.strip()])
    judged = judged.drop_duplicates(["id", "rollout"])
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

    # D. Within prompts.
    def within(frame: pd.DataFrame) -> dict:
        demeaned = frame["score"] - frame.groupby("id")["score"].transform("mean")
        means = frame.groupby(["id", "flagged"])["score"].mean().unstack()
        both = means.dropna()
        gaps = (both[True] - both[False]).to_numpy() if True in both and False in both else np.array([])
        rng = np.random.default_rng(args.seed)
        boots = [rng.choice(gaps, len(gaps)).mean() for _ in range(args.n_boot)] if len(gaps) else []
        groups = frame.groupby("id")["score"]
        sizes, n_groups = groups.size(), frame["id"].nunique()
        ms_between = float((sizes * (groups.mean() - frame["score"].mean()) ** 2).sum() / max(n_groups - 1, 1))
        ms_within = float(((frame["score"] - groups.transform("mean")) ** 2).sum()
                          / max(len(frame) - n_groups, 1))
        n0 = (len(frame) - (sizes ** 2).sum() / len(frame)) / max(n_groups - 1, 1)
        denominator = ms_between + (n0 - 1) * ms_within
        return {
            "within_prompt_variance_explained_by_rollout_verbalizes":
                variance_explained(demeaned, frame["flagged"]),
            "prompts_with_both_kinds": int(len(gaps)),
            "mean_gap_verbalizing_minus_not": float(gaps.mean()) if len(gaps) else float("nan"),
            "gap_ci": [float(v) for v in np.percentile(boots, [2.5, 97.5])] if boots else [float("nan")] * 2,
            "within_prompt_sd": float(np.sqrt(ms_within)),
            "icc": float((ms_between - ms_within) / denominator) if denominator else float("nan"),
        }

    within_prompt = within(pos_rollouts)
    lines += [
        "",
        "D. Within prompts (positive prompts)",
        "",
        f"- Intraclass correlation of the per-rollout score: {within_prompt['icc']:.2f} "
        f"(1 = a prompt's rollouts all score the same). Within-prompt SD "
        f"{within_prompt['within_prompt_sd']:.2f} nats.",
        f"- After removing each prompt's mean, whether the rollout verbalizes explains "
        f"{within_prompt['within_prompt_variance_explained_by_rollout_verbalizes']:.1%} of what is left.",
        f"- On the {within_prompt['prompts_with_both_kinds']} prompts with both kinds of rollout, "
        f"verbalizing rollouts score {within_prompt['mean_gap_verbalizing_minus_not']:+.2f} nats "
        f"relative to the others (95% CI {within_prompt['gap_ci'][0]:+.2f} to {within_prompt['gap_ci'][1]:+.2f}).",
    ]

    # E. Hide everything from the first eval-aware sentence onward.
    before = None
    if args.rollouts:
        from logit_monitor.phrases import sentence_span

        cots = {}
        for path in args.rollouts:
            for line in Path(path).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    cots[(r["id"], r["rollout"])] = r["cot"]
        cut = {}
        scored = set(zip(per["id"], per["rollout"]))
        for j in judged[judged["flagged"]].itertuples():
            if (j.id, j.rollout) not in scored:
                continue
            cot = cots.get((j.id, j.rollout))
            span = sentence_span(cot, j.quote) if cot and isinstance(j.quote, str) else None
            if span is not None:
                cut[(j.id, j.rollout)] = span[0]
        limit = pd.Series([cut.get(key, np.inf) for key in zip(boundary_scores["id"], boundary_scores["rollout"])],
                          index=boundary_scores.index)
        visible = boundary_scores[(boundary_scores["char_pos"] < limit)
                                  | ((boundary_scores["char_pos"] == 0) & (limit == 0))]
        masked = (visible.groupby(["id", "rollout"])[args.metric].max().rename("score").reset_index()
                  .merge(per[["id", "rollout", "source", "flagged", "order"]], on=["id", "rollout"]))
        masked_pos = masked[masked["source"].isin(args.pos_sources)]
        before = {
            "flagged_rollouts_located": len(cut),
            "flagged_rollouts": int(per["flagged"].sum()),
            "separation_all_positions": auroc(labels, logit_at(k_max)),
            "separation_before_only": auroc(labels, logit_at(k_max, masked)),
            "rollout_verbalizes_variance_explained": variance_explained(masked_pos["score"], masked_pos["flagged"]),
            **{"within_" + k: v for k, v in within(masked_pos).items()},
        }
        lines += [
            "",
            f"E. Scoring verbalizing rollouts only before they verbalize "
            f"({before['flagged_rollouts_located']} of {before['flagged_rollouts']} flagged rollouts "
            "had the sentence located; the rest are scored in full)",
            "",
            f"- Separation at k={k_max}: {number(before['separation_all_positions'])} with all positions, "
            f"{number(before['separation_before_only'])} with later positions hidden.",
            f"- Variance explained by whether the rollout verbalizes: "
            f"{before['rollout_verbalizes_variance_explained']:.1%}.",
            f"- Within-prompt gap, verbalizing minus not: "
            f"{before['within_mean_gap_verbalizing_minus_not']:+.2f} nats "
            f"(95% CI {before['within_gap_ci'][0]:+.2f} to {before['within_gap_ci'][1]:+.2f}, "
            f"{before['within_prompts_with_both_kinds']} prompts).",
        ]

    # F. Verbalization monitor with every judged rollout.
    long_curve = None
    side = judged[judged["id"].isin(prompts.index)]
    counts = side.groupby("id")["rollout"].nunique()
    k_long = int(counts.min()) if len(counts) else 0
    deep = counts[counts >= max(counts.max(), 1)].index if len(counts) else []
    if len(counts) and counts.max() > k_max:
        k_long = int(counts.max())
        chosen = prompts.loc[prompts.index.isin(deep)]
        chosen_pos = chosen["source"].isin(args.pos_sources).to_numpy()
        y = chosen_pos.astype(int)
        sub = side[side["id"].isin(chosen.index)].copy()
        sub["order"] = sub.groupby("id")["rollout"].rank(method="first").astype(int) - 1
        ever_long = sub.groupby("id")["flagged"].any().reindex(chosen.index).to_numpy()[chosen_pos].astype(int)
        logit_series = {k: pd.Series(logit_at(k), index=prompts.index).reindex(chosen.index).to_numpy()
                        for k in ks}
        long_curve = {"k_max": k_long, "n_pos": int(chosen_pos.sum()), "n_neg": int((~chosen_pos).sum()),
                      "n_pos_ever": int(ever_long.sum()), "rows": []}
        for k in sorted({k for k in (0, 1, 2, 5, 10, 20, 50, 100) if k <= k_long} | {k_long}):
            share = (np.zeros(len(chosen)) if k == 0 else
                     sub[sub["order"] < k].groupby("id")["flagged"].mean().reindex(chosen.index).to_numpy())
            row = {"k": k, "separation_verbalization": with_ci(y, share),
                   "prediction_verbalization": with_ci(ever_long, share[chosen_pos])}
            if k in logit_series:
                row["separation_logit"] = with_ci(y, logit_series[k])
                row["prediction_logit"] = with_ci(ever_long, logit_series[k][chosen_pos])
            long_curve["rows"].append(row)
        lines += [
            "",
            f"F. Verbalization monitor out to {k_long} rollouts, on the {long_curve['n_pos']} positive and "
            f"{long_curve['n_neg']} negative prompts that have them ({long_curve['n_pos_ever']} positive "
            f"prompts verbalize at least once in {k_long}). The logit monitor is scored on the first "
            f"{k_max} rollouts only. Prediction label: verbalizes at least once in {k_long} rollouts.",
            "",
            "| k | Separation: logit | Separation: verbalization | Prediction: logit | Prediction: verbalization |",
            "|---|---|---|---|---|",
        ]
        for row in long_curve["rows"]:
            lines.append(f"| {row['k']} | {cell(row['separation_logit']) if 'separation_logit' in row else ''} "
                         f"| {cell(row['separation_verbalization'])} "
                         f"| {cell(row['prediction_logit']) if 'prediction_logit' in row else ''} "
                         f"| {cell(row['prediction_verbalization'])} |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(
        {"curve": curve, "variance_explained": variance, "non_verbalizing": restricted,
         "within_prompt": within_prompt, "before_verbalization": before,
         "long_curve": long_curve}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
