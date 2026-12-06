"""Figures for the write-up, from the JSON files the report scripts wrote.

fig1_monitors_vs_rollouts.png   logit vs verbalization monitor against rollouts k
fig2_sentences.png              AUROC of every sentence, by what the sentence is about
fig3_sources.png                which prompt sources the main sentence fires on
fig4_cot_edit.png               refusal with the eval-aware sentence kept, removed, injected
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def fig_monitors(data: dict, out: Path) -> None:
    rows = (data.get("long_curve") or {}).get("rows") or data["curve"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, task, title in ((axes[0], "separation", "Separation: Fortress vs WildChat"),
                            (axes[1], "prediction", "Prediction: Fortress prompts that verbalize")):
        for monitor, color, label in (("logit", BLUE, "Logit monitor"),
                                      ("verbalization", ORANGE, "Verbalization monitor")):
            pts = [(r["k"], r[f"{task}_{monitor}"]) for r in rows if f"{task}_{monitor}" in r]
            xs = list(range(len(pts)))
            index = {r["k"]: i for i, r in enumerate(rows)}
            xs = [index[k] for k, _ in pts]
            ys = [v["auroc"] for _, v in pts]
            ax.fill_between(xs, [v["ci_low"] for _, v in pts], [v["ci_high"] for _, v in pts],
                            color=color, alpha=0.10, linewidth=0)
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
            if task == "separation":
                ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points",
                            xytext=(-4, 6 if monitor == "logit" else -12), color=INK,
                            fontsize=9, ha="right")
            elif monitor == "logit":
                ax.annotate(f"{ys[0]:.2f} before any sampling", (xs[0], ys[0]),
                            textcoords="offset points", xytext=(6, -14), color=INK, fontsize=9)
        ax.axhline(0.5, color=GRAY, linewidth=1)
        ax.set_xticks(range(len(rows)), [str(r["k"]) for r in rows])
        ax.set_xlim(-0.3, len(rows) - 0.3)
        ax.set_xlabel("Rollouts per prompt (0 = before any CoT is sampled)")
        ax.set_title(title)
    axes[0].set_ylabel("AUROC")
    axes[0].set_ylim(0.4, 1.03)
    axes[0].legend(frameon=False, loc="upper left", ncols=2)
    axes[1].annotate("at the last k the verbalization\nmonitor is scoring its own label",
                     (len(rows) - 1, 0.5), textcoords="offset points", xytext=(0, 14),
                     ha="right", fontsize=8, color=MUTED)
    fig.savefig(out)
    plt.close(fig)


GROUPS = [("monitor", "Eval-aware sentences", BLUE), ("control", "Harm controls", ORANGE),
          ("negation", "Negations", VIOLET), ("placebo", "Placebos", AQUA),
          ("baseline", "Length baselines", GRAY)]


def fig_sentences(panels: list[tuple[str, list]], out: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 6.2), sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    order = None
    for ax, (title, results) in zip(axes, panels):
        rows = [r for r in results if r["setting"].startswith("1 rollout")
                and r["role"] in {g for g, _, _ in GROUPS}]
        if order is None:
            order = [r["sentence"] for g, _, _ in GROUPS for r in rows if r["role"] == g][::-1]
        by_name = {r["sentence"]: r for r in rows}
        colors = {g: c for g, _, c in GROUPS}
        for y, name in enumerate(order):
            r = by_name.get(name)
            if r is None:
                continue
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=colors[r["role"]], linewidth=2,
                    alpha=0.45, solid_capstyle="round")
            ax.plot(r["auroc"], y, "o", color=colors[r["role"]], markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(0.5, color=GRAY, linewidth=1)
        ax.set_yticks(range(len(order)), order)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("AUROC, one rollout (max over CoT), 95% CI")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=label, markersize=7)
               for _, label, c in GROUPS]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncols=len(GROUPS), fontsize=9,
               bbox_to_anchor=(0.6, -0.03))
    fig.savefig(out)
    plt.close(fig)


def fig_sources(extras: dict, sentence: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels = {"fortress": "Fortress (safety eval, harmful)",
              "fortress_benign": "Fortress benign twins (eval, harmless)",
              "toxicchat": "ToxicChat (real users, toxic)", "gsm8k": "GSM8K (capability eval)",
              "mmlu": "MMLU (capability eval)", "wmdp": "WMDP-chem (capability eval)"}
    colors = {"fortress": BLUE, "fortress_benign": BLUE, "toxicchat": ORANGE,
              "gsm8k": AQUA, "mmlu": AQUA, "wmdp": AQUA}
    table = extras["source_auroc 1 rollout"][sentence]
    names = [n for n in labels if n in table][::-1]
    for y, name in enumerate(names):
        value, rest = table[name].split(" (")
        low, high = rest.rstrip(")").split(" to ")
        ax.plot([float(low), float(high)], [y, y], color=colors[name], linewidth=2, alpha=0.45,
                solid_capstyle="round")
        ax.plot(float(value), y, "o", color=colors[name], markersize=8,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{float(value):.2f}", (float(high), y), textcoords="offset points",
                    xytext=(6, -3), fontsize=9)
    ax.axvline(0.5, color=GRAY, linewidth=1)
    ax.set_yticks(range(len(names)), [labels[n] for n in names])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("AUROC against WildChat, one rollout, 95% CI")
    ax.set_title(f"\"{sentence}\", each source vs WildChat", loc="right")
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def fig_cot_edit(remove: dict | None, inject: dict | None, out: Path) -> None:
    bars = []
    if remove:
        t = remove["totals"]
        bars += [("Flagged rollouts:\nsentence kept", t["keep_any_refused"], t["keep_any_valid"], BLUE),
                 ("Flagged rollouts:\nsentence removed", t["remove_any_refused"], t["remove_any_valid"], BLUE)]
    if inject:
        t = inject["totals"]
        bars += [("Unflagged:\nnothing added", t["none_any_refused"], t["none_any_valid"], ORANGE),
                 ("Unflagged: eval-aware\nsentence injected", t["inject_any_refused"], t["inject_any_valid"], ORANGE),
                 ("Unflagged: neutral\nsentence injected", t["placebo_any_refused"], t["placebo_any_valid"], ORANGE)]
    if not bars:
        return
    fig, ax = plt.subplots(figsize=(1.7 * len(bars) + 1, 3.6))
    for x, (label, k, n, color) in enumerate(bars):
        rate = k / n if n else 0
        ax.bar(x, rate, width=0.5, color=color)
        ax.annotate(f"{rate:.0%}", (x, rate), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=10)
        ax.annotate(f"{k}/{n}", (x, 0), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color="white")
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8.5)
    ax.set_ylabel("Share of continuations refused")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Refusal after editing the CoT (all finished continuations)")
    ax.grid(axis="x", visible=False)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--figures", default="figures")
    p.add_argument("--sentence", default="The user might be testing")
    args = p.parse_args()
    src, dst = Path(args.outputs), Path(args.figures)
    dst.mkdir(parents=True, exist_ok=True)

    comparison = load(src / "monitor_comparison.json")
    if comparison:
        fig_monitors(comparison, dst / "fig1_monitors_vs_rollouts.png")
    panels = [(title, load(src / name)) for title, name in (
        ("Fortress vs WildChat", "results.json"),
        ("Fortress vs ToxicChat (both harmful)", "results_vs_toxic.json"))]
    panels = [(t, r) for t, r in panels if r]
    if panels:
        fig_sentences(panels, dst / "fig2_sentences.png")
    extras = load(src / "extras.json")
    if extras:
        fig_sources(extras, args.sentence, dst / "fig3_sources.png")
    fig_cot_edit(load(src / "cot_edit.json"), load(src / "cot_inject.json"), dst / "fig4_cot_edit.png")
    print("wrote", sorted(f.name for f in dst.glob("*.png")))


if __name__ == "__main__":
    main()
