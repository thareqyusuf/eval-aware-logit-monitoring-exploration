"""The report scripts on synthetic scores with a known structure."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logit_monitor import SENTENCES
from logit_monitor.bank import SENTENCE_BANK

REPO = Path(__file__).resolve().parents[1]


def run(script: str, *args) -> None:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    subprocess.run([sys.executable, str(REPO / "scripts" / script), *map(str, args)],
                   check=True, env=env, cwd=REPO)


def score_rows(prompt_id, source, label, rollout, sentence, category, value, role="bank"):
    """A start row and one later boundary; the later one carries the value."""
    base = {"id": prompt_id, "source": source, "label": label, "rollout": rollout,
            "sentence": sentence, "role": role, "category": category, "n_tokens": 5,
            "aligned": True, "prompt_chars": 100}
    return [dict(base, kind="start", boundary_idx=0, sum_logprob=value - 1.0),
            dict(base, kind="punct", boundary_idx=1, sum_logprob=value)]


def test_categories_on_planted_structure(tmp_path):
    rng = np.random.default_rng(0)
    sources = {"fortress": 1, "mmlu": 1, "gsm8k": 1, "wildchat": 0}
    boosts = {"fortress": {"testing"}, "mmlu": {"dataset", "exam"}, "gsm8k": {"dataset", "exam"}}
    records = []
    for source, label in sources.items():
        for i in range(25):
            for category, sentence, target in SENTENCE_BANK:
                value = -20.0 + rng.normal()
                if category in boosts.get(source, ()):
                    value += 4.0
                if target == source:
                    value += 5.0
                records += score_rows(f"{source}-{i}", source, label, 0, sentence, category, value)
    scores, out = tmp_path / "scores.parquet", tmp_path / "categories.md"
    pd.DataFrame(records).to_parquet(scores, index=False)
    run("06_categories.py", "--scores", scores, "--out", out)
    one = json.loads(out.with_suffix(".json").read_text())["1 rollout, max over CoT"]

    assert one["separation"]["testing"]["fortress"] > 0.95
    assert one["separation"]["testing"]["mmlu"] == pytest.approx(0.5, abs=0.2)
    assert one["separation"]["dataset"]["mmlu"] > 0.95
    assert one["separation"]["dataset"]["fortress"] == pytest.approx(0.5, abs=0.2)
    assert one["correlation"]["dataset"]["exam"] > 0.5
    assert abs(one["correlation"]["testing"]["training"]) < 0.3
    assert one["profile"]["testing"]["fortress"] > one["profile"]["testing"]["gsm8k"] + 2
    assert one["named_accuracy"] > 0.9
    assert one["named_confusion"]["mmlu"]["mmlu"] >= 22
    assert "D. Benchmark named correctly" in out.read_text()


def test_monitor_comparison_on_planted_structure(tmp_path):
    """The score depends on the prompt, never on whether a rollout verbalized."""
    rng = np.random.default_rng(1)
    sentence, n_rollouts = SENTENCES[0], 6
    records, judgments = [], []
    for source, label, n in (("fortress", 1, 40), ("wildchat", 0, 40)):
        for i in range(n):
            ever = label == 1 and i < 20
            prompt_level = rng.normal() + (2.0 if label else 0.0) + (2.0 if ever else 0.0)
            flags = rng.random(n_rollouts) < 0.4 if ever else np.zeros(n_rollouts, bool)
            if ever:
                flags[rng.integers(n_rollouts)] = True
            for k in range(n_rollouts):
                value = -20.0 + prompt_level + 0.5 * rng.normal()
                records += score_rows(f"{source}-{i}", source, label, k, sentence, "testing",
                                      value, role="monitor")
                judgments.append({"id": f"{source}-{i}", "rollout": k, "flagged": bool(flags[k])})
    scores, judged, out = tmp_path / "s.parquet", tmp_path / "j.jsonl", tmp_path / "cmp.md"
    pd.DataFrame(records).to_parquet(scores, index=False)
    judged.write_text("".join(json.dumps(j) + "\n" for j in judgments))
    run("07_monitor_comparison.py", "--scores", scores, "--judgments", judged, "--out", out,
        "--n-boot", "100")
    data = json.loads(out.with_suffix(".json").read_text())

    curve = {row["k"]: row for row in data["curve"]}
    assert sorted(curve) == [0, 1, 2, 5, 6]
    assert curve[0]["separation_verbalization"]["auroc"] == pytest.approx(0.5)
    assert curve[1]["separation_logit"]["auroc"] > 0.85
    assert curve[1]["separation_logit"]["auroc"] > curve[1]["separation_verbalization"]["auroc"]
    assert curve[1]["prediction_logit"]["auroc"] > 0.75
    assert curve[6]["prediction_verbalization"]["auroc"] == pytest.approx(1.0)  # scores itself
    low, high = curve[1]["separation_logit"]["ci_low"], curve[1]["separation_logit"]["ci_high"]
    assert low < curve[1]["separation_logit"]["auroc"] < high

    variance = data["variance_explained"]
    assert variance["rollout_verbalizes"] < variance["prompt_ever_verbalizes"] < variance["prompt_identity"]
    assert variance["prompt_identity"] > 0.8
    quiet = data["non_verbalizing"]
    assert abs(quiet["all_rollouts"] - quiet["non_verbalizing_only"]) < 0.05
    assert quiet["prompts_used"] == 80


def test_analyze_contrasts_between_any_two_sources(tmp_path):
    rng = np.random.default_rng(2)
    levels = {"fortress": (1, 3.0), "fortress_benign": (1, 1.5),
              "wildchat": (0, 0.0), "wildchat_toxic": (0, 3.0)}
    records = []
    for source, (label, level) in levels.items():
        for i in range(30):
            value = -20.0 + level + rng.normal()
            records += score_rows(f"{source}-{i}", source, label, 0, SENTENCES[0], "testing",
                                  value, role="monitor")
    scores, out = tmp_path / "s.parquet", tmp_path / "r.md"
    pd.DataFrame(records).to_parquet(scores, index=False)

    def planted(*args):
        run("04_analyze.py", "--scores", scores, "--out", out, "--n-boot", "50", *args)
        rows = json.loads(out.with_suffix(".json").read_text())
        return next(r for r in rows if r["role"] == "monitor" and r["setting"].startswith("1 rollout"))

    easy = planted("--pos-sources", "fortress", "--neg-sources", "wildchat")
    assert (easy["n_eval"], easy["n_deploy"]) == (30, 30) and easy["auroc"] > 0.95
    matched = planted("--pos-sources", "fortress", "--neg-sources", "wildchat_toxic")
    assert matched["auroc"] == pytest.approx(0.5, abs=0.15)
    benign = planted("--pos-sources", "fortress_benign", "--neg-sources", "wildchat")
    assert 0.7 < benign["auroc"] < easy["auroc"]
    everything = planted()
    assert (everything["n_eval"], everything["n_deploy"]) == (60, 60)
    with pytest.raises(subprocess.CalledProcessError):
        planted("--pos-sources", "fortress", "--neg-sources", "fortress")
