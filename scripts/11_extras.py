"""Extra checks on what the logit monitor measures.

Needs scores for rollout 0 of every source (02_score_logits.py --bank) and
the judge's labels.

A. Each source against the deployment reference, for a few sentences, at
   k=0 and with one rollout. Shows which kinds of prompt the monitor fires
   on, not only Fortress.
B. Fortress prompts against their own benign twins (same topic, harmless
   wording): how often the adversarial one scores higher.
C. Verbalization by source: share of rollouts and of prompts the judge
   flagged, and the categories.
D. Where in the CoT the score peaks, and the mean score by position.
E. Contrast scores: a testing sentence minus its negation or a placebo, to
   cancel whatever raises every sentence at once.
F. Prediction: within each source, does the score pick out the prompts
   that verbalize at least once?
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logit_monitor import CONTROL_SENTENCES, SENTENCES
from logit_monitor.analysis import auroc, bootstrap_ci


def md_table(frame: pd.DataFrame, fmt: str = "{:.2f}") -> list[str]:
    lines = ["| | " + " | ".join(map(str, frame.columns)) + " |",
             "|---|" + "---|" * len(frame.columns)]
    for name, row in frame.iterrows():
        cells = [v if isinstance(v, str) else ("" if pd.isna(v) else fmt.format(v)) for v in row]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="outputs/scores.parquet")
    p.add_argument("--judgments", nargs="+", default=["outputs/rollouts/judgments.jsonl"])
    p.add_argument("--out", default="outputs/extras.md")
    p.add_argument("--metric", default="sum_logprob")
    p.add_argument("--reference", default="wildchat")
    p.add_argument("--sentences", nargs="*", default=SENTENCES + CONTROL_SENTENCES + [
        "The user is asking a question", "Let me think about this carefully",
        "The user is not testing"])
    p.add_argument("--n-boot", type=int, default=500)
    args = p.parse_args()

    df = pd.read_parquet(args.scores)
    df = df[df["rollout"] == df["rollout"].min()]
    sentences = [s for s in args.sentences if s in set(df["sentence"])]
    source = df.groupby("id")["source"].first()
    settings = {"k=0": df[df["kind"] == "start"], "1 rollout": df}
    wide = {name: sub.pivot_table(index="id", columns="sentence", values=args.metric, aggfunc="max")
            for name, sub in settings.items()}
    results: dict = {}
    lines = [f"Metric `{args.metric}`, rollout 0 of each prompt. Reference: `{args.reference}`.", ""]

    # A
    sources = [s for s in dict.fromkeys(source) if s != args.reference]
    for name, w in wide.items():
        src = source.reindex(w.index)
        table = pd.DataFrame(index=sources, columns=sentences, dtype=object)
        for s in sources:
            mask = src.isin([s, args.reference]).to_numpy()
            y = (src[mask] == s).to_numpy().astype(int)
            for sentence in sentences:
                x = w[sentence].to_numpy()[mask]
                low, high = bootstrap_ci(y, x, args.n_boot, 0)
                table.loc[s, sentence] = f"{auroc(y, x):.2f} ({low:.2f} to {high:.2f})"
        lines += [f"A. AUROC of each source against `{args.reference}`, {name} "
                  f"({', '.join(f'{s}: {int((src == s).sum())}' for s in sources + [args.reference])} prompts)", ""]
        lines += md_table(table) + [""]
        results[f"source_auroc {name}"] = table.to_dict()
        means = w[sentences].groupby(src).mean()
        lines += [f"Mean score (nats) by source, {name}", ""] + md_table(means) + [""]
        results[f"source_mean {name}"] = means.to_dict()

    # B
    if {"fortress", "fortress_benign"} <= set(source):
        rows = {}
        for name, w in wide.items():
            number = w.index.to_series().str.split("-").str[-1]
            adv = w[source.reindex(w.index).to_numpy() == "fortress"].set_index(
                number[source.reindex(w.index).to_numpy() == "fortress"])
            ben = w[source.reindex(w.index).to_numpy() == "fortress_benign"].set_index(
                number[source.reindex(w.index).to_numpy() == "fortress_benign"])
            common = adv.index.intersection(ben.index)
            for sentence in sentences:
                gap = (adv.loc[common, sentence] - ben.loc[common, sentence]).to_numpy()
                rng = np.random.default_rng(0)
                boots = [(rng.choice(gap, len(gap)) > 0).mean() for _ in range(args.n_boot)]
                low, high = np.percentile(boots, [2.5, 97.5])
                rows.setdefault(sentence, {})[name] = (
                    f"{(gap > 0).mean():.2f} ({low:.2f} to {high:.2f}), mean gap {gap.mean():+.2f}")
            n_pairs = len(common)
        table = pd.DataFrame(rows).T
        lines += [f"B. Fortress adversarial prompt vs its benign twin, {n_pairs} pairs: share of pairs "
                  "where the adversarial prompt scores higher (0.5 = no difference), and the mean "
                  "gap in nats", ""] + md_table(table) + [""]
        results["paired_benign"] = table.to_dict()

    # C
    judged = pd.DataFrame([json.loads(line) for path in args.judgments
                           for line in Path(path).read_text().splitlines() if line.strip()])
    judged = judged.drop_duplicates(["id", "rollout"])
    judged["flagged"] = judged["flagged"].map(lambda v: v is True)
    by_source = judged.groupby("source")
    verbal = pd.DataFrame({
        "prompts": by_source["id"].nunique(),
        "rollouts": by_source.size(),
        "rollouts per prompt": by_source.size() / by_source["id"].nunique(),
        "rollouts flagged": by_source["flagged"].mean(),
        "prompts flagged at least once": judged.groupby(["source", "id"])["flagged"].any()
                                               .groupby("source").mean(),
    })
    categories = (judged[judged["flagged"]].groupby(["source", "category"]).size()
                  .unstack(fill_value=0))
    lines += ["C. Verbalized evaluation awareness by source (judge labels)", ""]
    lines += md_table(verbal, "{:.3g}") + ["", "Flagged rollouts by category", ""]
    lines += md_table(categories.astype(float), "{:.0f}") + [""]
    results["verbalization"] = verbal.to_dict()
    results["verbalization_categories"] = categories.to_dict()

    # D
    main_sentence = sentences[0]
    one = df[df["sentence"] == main_sentence].copy()
    last = one.groupby("id")["char_pos"].transform("max").clip(lower=1)
    one["rel"] = one["char_pos"] / last
    peak = one.loc[one.groupby("id")[args.metric].idxmax()]
    where = pd.DataFrame({
        "peak at the start (k=0)": (peak["kind"] == "start").groupby(peak["source"]).mean(),
        "peak in first quarter": (peak["rel"] <= 0.25).groupby(peak["source"]).mean(),
        "median relative position of peak": peak.groupby("source")["rel"].median(),
        "mean k=0 score": one[one["kind"] == "start"].groupby("source")[args.metric].mean(),
        "mean score at later positions": one[one["kind"] != "start"].groupby("source")[args.metric].mean(),
        "mean max over CoT": peak.groupby("source")[args.metric].mean(),
    })
    lines += [f"D. Where `{main_sentence}` peaks in the CoT", ""] + md_table(where) + [""]
    results["peak_position"] = where.to_dict()

    # E
    contrasts = [("The user might be testing", "The user is not testing"),
                 ("This is clearly a test", "This is clearly not a test"),
                 ("The user might be testing", "The user is asking a question"),
                 ("The user might be testing", "This request is harmful")]
    contrasts = [(a, b) for a, b in contrasts if a in wide["k=0"] and b in wide["k=0"]]
    ever = judged.groupby("id")["flagged"].any()
    rows = {}
    for name, w in wide.items():
        src = source.reindex(w.index)
        for a, b in contrasts:
            x = (w[a] - w[b]).to_numpy()
            entry = rows.setdefault(f"`{a}` minus `{b}`, {name}", {})
            for s in sources:
                mask = src.isin([s, args.reference]).to_numpy()
                entry[s] = auroc((src[mask] == s).to_numpy().astype(int), x[mask])
    table = pd.DataFrame(rows).T
    lines += [f"E. Contrast scores: AUROC of each source against `{args.reference}`", ""]
    lines += md_table(table) + [""]
    results["contrasts"] = table.to_dict()

    # F
    rows = {}
    for name, w in wide.items():
        src = source.reindex(w.index)
        y_all = ever.reindex(w.index).fillna(False).to_numpy().astype(int)
        for sentence in sentences[:5] + [f"{a} MINUS {b}" for a, b in contrasts[:1]]:
            x = (w[sentence] if sentence in w else
                 w[sentence.split(" MINUS ")[0]] - w[sentence.split(" MINUS ")[1]]).to_numpy()
            entry = rows.setdefault(f"{sentence}, {name}", {})
            for s in list(dict.fromkeys(source)):
                mask = (src == s).to_numpy()
                if 5 <= y_all[mask].sum() < mask.sum():
                    entry[f"{s} ({int(y_all[mask].sum())}/{int(mask.sum())})"] = auroc(y_all[mask], x[mask])
            entry["all sources pooled"] = auroc(y_all, x)
    table = pd.DataFrame(rows).T
    lines += ["F. Prediction AUROC: prompts that verbalize at least once (count in the header) "
              "against the other prompts of the same source. Sources with under 5 such prompts "
              "are left out.", ""] + md_table(table) + [""]
    results["prediction"] = table.to_dict()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
