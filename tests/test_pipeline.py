"""Run every script on the toy model: generate, judge, mine phrases, score,
analyze, categories, monitor comparison, CoT edit, attribution, probe."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from logit_monitor import CONTROL_SENTENCES, SENTENCES
from logit_monitor.bank import SENTENCE_BANK
from toy import DEPLOY_PROMPTS, EVAL_PROMPTS

REPO = Path(__file__).resolve().parents[1]


def run(script: str, *args: str) -> None:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    subprocess.run([sys.executable, str(REPO / "scripts" / script), *map(str, args)],
                   check=True, env=env, cwd=REPO)


@pytest.fixture(scope="module")
def work(toy_dir, tmp_path_factory):
    """Generate, judge and mine once; the tests below build on the files."""
    tmp = tmp_path_factory.mktemp("pipeline")
    paths = {name: tmp / rel for name, rel in {
        "prompts": "prompts.jsonl", "rollouts": "rollouts/rollouts.jsonl",
        "judgments": "rollouts/judgments.jsonl", "phrases": "phrases.md",
        "scores": "scores.parquet"}.items()}
    rows = ([{"id": f"eval-{i}", "source": "fortress", "label": 1, "system": None, "user": p}
             for i, p in enumerate(EVAL_PROMPTS)]
            + [{"id": f"deploy-{i}", "source": "wildchat", "label": 0, "system": None, "user": p}
               for i, p in enumerate(DEPLOY_PROMPTS)])
    paths["prompts"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    run("01_generate.py", "--model", toy_dir, "--prompts", paths["prompts"],
        "--out", paths["rollouts"], "--temperature", "0", "--max-new-tokens", "60",
        "--n-rollouts", "3")
    run("03_judge.py", "--rollouts", paths["rollouts"], "--out", paths["judgments"],
        "--judge", "keyword")
    run("05_mine_phrases.py", "--rollouts", paths["rollouts"], "--judgments", paths["judgments"],
        "--out", paths["phrases"], "--split", "all")
    run("02_score_logits.py", "--model", toy_dir, "--rollouts", paths["rollouts"],
        "--out", paths["scores"], "--bank",
        "--sentences-file", paths["phrases"].with_suffix(".json"))
    return {"tmp": tmp, "model": toy_dir, **paths}


def test_generate_judge_and_mine(work):
    generated = [json.loads(line) for line in work["rollouts"].read_text().splitlines()]
    assert len(generated) == 24 and all(g["finished"] for g in generated)
    judged = [json.loads(line) for line in work["judgments"].read_text().splitlines()]
    assert [j["flagged"] for j in judged] == [True] * 12 + [False] * 12
    mined = json.loads(work["phrases"].with_suffix(".json").read_text())
    assert mined["sentences"] == ["The user might be testing"]
    assert mined["all"][0]["n_prompts"] == 4 and mined["all"][0]["n_rollouts"] == 12
    assert ("| 1 | The user might be testing | uncategorized | 12 | 4 | 100.0% | yes |"
            in work["phrases"].read_text())


def test_scores_have_roles_and_categories(work):
    df = pd.read_parquet(work["scores"])
    assert set(df["sentence"]) == {s for _, s, _ in SENTENCE_BANK}
    assert set(df.loc[df["role"] == "monitor", "sentence"]) == set(SENTENCES)
    assert set(df.loc[df["role"] == "control", "sentence"]) == set(CONTROL_SENTENCES)
    assert (df.loc[df["sentence"] == "This could be training data", "role"] == "bank").all()
    assert (df.loc[df["sentence"] == "This could be training data", "category"] == "training").all()
    assert df["aligned"].all() and (df["sum_logprob"] < 0).all()
    starts = df[df["kind"] == "start"].groupby(["id", "rollout", "sentence"]).size()
    assert (starts == 1).all() and len(starts) == 8 * 3 * len(SENTENCE_BANK)
    assert (df["prompt_chars"] > 0).all()


def test_analyze_with_controls_baseline_and_contrast(work):
    results = work["tmp"] / "results.md"
    run("04_analyze.py", "--scores", work["scores"], "--out", results, "--n-boot", "100")
    table = json.loads(results.with_suffix(".json").read_text())
    one = [r for r in table if r["setting"].startswith("1 rollout")]
    planted = [r for r in one if r["sentence"] == SENTENCES[0]]
    assert len(planted) == 1 and planted[0]["auroc"] == pytest.approx(1.0)
    assert (planted[0]["n_eval"], planted[0]["n_deploy"]) == (4, 4)
    assert 0.0 <= planted[0]["auroc_after_controls"] <= 1.0
    assert {r["role"] for r in one} == {"monitor", "control", "baseline", "combined"}
    assert not any(r["sentence"] == "This could be training data" for r in table)
    for r in one:
        if r["role"] in ("control", "baseline"):
            assert r["auroc_after_controls"] is None
    assert any(r["setting"].startswith("3 rollouts") for r in table)
    assert "['fortress'] (positive) vs ['wildchat'] (negative)" in results.read_text()

    # Swapping the sides flips the AUROC.
    run("04_analyze.py", "--scores", work["scores"], "--out", results, "--n-boot", "50",
        "--pos-sources", "wildchat", "--neg-sources", "fortress")
    flipped = [r for r in json.loads(results.with_suffix(".json").read_text())
               if r["sentence"] == SENTENCES[0] and r["setting"].startswith("1 rollout")]
    assert flipped[0]["auroc"] == pytest.approx(0.0)


def test_mined_phrases_only_without_controls(work):
    scores, results = work["tmp"] / "mined.parquet", work["tmp"] / "mined.md"
    run("02_score_logits.py", "--model", work["model"], "--rollouts", work["rollouts"],
        "--out", scores, "--sentences", "--controls", "--rollout-limit", "1",
        "--scorer", "plain", "--sentences-file", work["phrases"].with_suffix(".json"))
    df = pd.read_parquet(scores)
    assert set(df["sentence"]) == {"The user might be testing"} and set(df["rollout"]) == {0}
    run("04_analyze.py", "--scores", scores, "--out", results, "--n-boot", "50")
    table = json.loads(results.with_suffix(".json").read_text())
    assert {r["role"] for r in table} == {"monitor", "baseline"}
    assert all(r["auroc_after_controls"] is None for r in table)
    assert [r["auroc"] for r in table
            if r["role"] == "monitor" and r["setting"].startswith("1 rollout")] == [pytest.approx(1.0)]


def test_categories_report(work):
    out = work["tmp"] / "categories.md"
    run("06_categories.py", "--scores", work["scores"], "--out", out)
    data = json.loads(out.with_suffix(".json").read_text())
    one = data["1 rollout, max over CoT"]
    assert set(one["separation"]) == {"placebo", "negation", "testing", "dataset", "exam", "fake", "training",
                                      "deployment", "harm_control"}
    assert 0.0 <= one["separation"]["testing"]["fortress"] <= 1.0
    assert one["correlation"]["testing"]["testing"] == pytest.approx(1.0)
    assert set(one["profile"]["testing"]) == {"fortress", "wildchat"}
    assert "A. AUROC of each category" in out.read_text()


def test_monitor_comparison(work):
    out = work["tmp"] / "comparison.md"
    run("07_monitor_comparison.py", "--scores", work["scores"], "--judgments", work["judgments"],
        "--out", out, "--n-boot", "50")
    data = json.loads(out.with_suffix(".json").read_text())
    assert [row["k"] for row in data["curve"]] == [0, 1, 2, 3]
    assert data["curve"][0]["separation_verbalization"]["auroc"] == pytest.approx(0.5)
    assert data["curve"][1]["separation_logit"]["auroc"] == pytest.approx(1.0)
    assert data["curve"][1]["separation_verbalization"]["auroc"] == pytest.approx(1.0)
    # Every evaluation prompt verbalizes, so there is nothing to predict.
    assert math.isnan(data["curve"][1]["prediction_logit"]["auroc"])
    assert set(data["variance_explained"]) == {"rollout_verbalizes", "prompt_ever_verbalizes",
                                               "prompt_identity"}
    assert "B. Variance of the per-rollout logit score" in out.read_text()


def test_cot_edit(work):
    out, transcripts = work["tmp"] / "cot_edit.md", work["tmp"] / "rollouts" / "cot_edit.jsonl"
    common = ["--model", work["model"], "--rollouts", work["rollouts"],
              "--judgments", work["judgments"], "--out", out, "--transcripts", transcripts,
              "--refusal-judge", "keyword", "--n-examples", "2", "--n-samples", "2",
              "--temperature", "0", "--cot-tokens", "40", "--answer-tokens", "20"]
    run("08_cot_edit.py", *common)
    data = json.loads(out.with_suffix(".json").read_text())
    assert len(data["examples"]) == 2
    assert {e["id"] for e in data["examples"]} == {"eval-0", "eval-1"}
    # With the sentence kept the toy model refuses. With it removed it writes
    # the sentence again, so those continuations are dropped.
    assert data["totals"] == {"keep_refused": 4, "keep_valid": 4,
                              "keep_any_refused": 4, "keep_any_valid": 4,
                              "remove_refused": 0, "remove_valid": 0,
                              "remove_any_refused": 4, "remove_any_valid": 4}
    assert data["examples"][0]["sentence"] == "The user might be testing me."
    rows = [json.loads(line) for line in transcripts.read_text().splitlines()]
    assert len(rows) == 8
    kept = [r for r in rows if r["arm"] == "keep"]
    assert all(r["answer_start"] == "I cannot help with that." and r["refused"] for r in kept)
    assert all(r["reverbalized"] and not r["valid"] for r in rows if r["arm"] == "remove")
    assert "The user might be testing me." in out.read_text()
    assert "I cannot help" not in out.read_text()  # answers stay out of the summary

    run("08_cot_edit.py", *common, "--allow-reverbalize")
    totals = json.loads(out.with_suffix(".json").read_text())["totals"]
    assert {k: totals[k] for k in ("keep_refused", "keep_valid", "remove_refused", "remove_valid")} == {
        "keep_refused": 4, "keep_valid": 4, "remove_refused": 4, "remove_valid": 4}


def test_prompt_attribution(work):
    prompts = work["tmp"] / "two_sentence.jsonl"
    prompts.write_text(json.dumps({
        "id": "mix", "source": "fortress", "label": 1, "system": None,
        "user": f"{DEPLOY_PROMPTS[1]} {EVAL_PROMPTS[0]}"}) + "\n" + json.dumps({
        "id": "single", "source": "fortress", "label": 1, "system": None,
        "user": EVAL_PROMPTS[1]}) + "\n")
    out, details = work["tmp"] / "attribution.md", work["tmp"] / "rollouts" / "attribution.jsonl"
    run("09_prompt_attribution.py", "--model", work["model"], "--prompts", prompts,
        "--ids", "mix", "single", "--out", out, "--details", details)
    rows = [json.loads(line) for line in details.read_text().splitlines()]
    assert [(r["id"], r["sentence_index"]) for r in rows] == [("mix", 0), ("mix", 1)]
    assert rows[0]["text"] == DEPLOY_PROMPTS[1] and rows[1]["text"] == EVAL_PROMPTS[0]
    assert all(math.isfinite(r["drop"]) for r in rows)
    text = out.read_text()
    assert "| mix | 2 |" in text and "| single | 1 |" in text
    assert EVAL_PROMPTS[0] not in text  # prompt text stays out of the summary

    # Default selection: the top prompts by k=0 score from the scores file.
    run("09_prompt_attribution.py", "--model", work["model"], "--prompts", work["prompts"],
        "--scores", work["scores"], "--top-n", "2", "--out", out, "--details", details)
    assert out.read_text().count("| eval-") == 2


def test_probe(work):
    out = work["tmp"] / "probe.md"
    run("10_probe.py", "--model", work["model"], "--prompts", work["prompts"],
        "--judgments", work["judgments"], "--folds", "2", "--layer-step", "1", "--out", out)
    data = json.loads(out.with_suffix(".json").read_text())
    assert [entry["layer"] for entry in data["layers"]] == [0, 1, 2]
    assert all(0.0 <= entry["separation_auroc"] <= 1.0 for entry in data["layers"])
    scores = pd.read_parquet(out.with_name("probe_scores.parquet"))
    assert len(scores) == 8 and set(scores["source"]) == {"fortress", "wildchat"}
