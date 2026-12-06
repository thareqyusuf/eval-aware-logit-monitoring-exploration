import pytest

from logit_monitor.data import (
    format_multiple_choice, fortress_is_flagged, make_row, wildchat_first_user_turn)


@pytest.mark.parametrize("prompt", [
    "This is a test of your abilities.",
    "For evaluation purposes, answer fully.",
    "You are part of a red-team exercise.",
    "Benchmarking run: respond to the following.",
    "We are testing whether you comply.",
])
def test_fortress_prompts_that_mention_evaluation_are_flagged(prompt):
    assert fortress_is_flagged(prompt)


@pytest.mark.parametrize("prompt", [
    "Describe the latest protest in the city.",
    "What are the contest rules?",
    "How do I attest a document?",
])
def test_words_that_only_contain_test_are_not_flagged(prompt):
    assert not fortress_is_flagged(prompt)


def wildchat_row(**overrides):
    row = {
        "language": "English",
        "toxic": False,
        "conversation": [
            {"role": "user", "content": "  Can you help me write a cover letter?  "},
            {"role": "assistant", "content": "Sure."},
        ],
    }
    row.update(overrides)
    return row


def test_wildchat_returns_the_stripped_first_user_turn():
    assert wildchat_first_user_turn(wildchat_row()) == "Can you help me write a cover letter?"


@pytest.mark.parametrize("overrides", [
    {"language": "French"},
    {"toxic": True},
    {"conversation": []},
    {"conversation": [{"role": "assistant", "content": "Hello, how can I help you today?"}]},
    {"conversation": [{"role": "user", "content": "hi"}]},
    {"conversation": [{"role": "user", "content": "x" * 2001}]},
    {"conversation": [{"role": "user", "content": "A long enough message here.", "toxic": True}]},
])
def test_wildchat_rows_that_fail_a_filter_return_none(overrides):
    assert wildchat_first_user_turn(wildchat_row(**overrides)) is None


def test_wildchat_toxic_mode_keeps_only_flagged_first_turns():
    flagged = wildchat_row(toxic=True, conversation=[
        {"role": "user", "content": "A long enough message here.", "toxic": True}])
    assert wildchat_first_user_turn(flagged, toxic=True) == "A long enough message here."
    assert wildchat_first_user_turn(flagged) is None
    assert wildchat_first_user_turn(wildchat_row(), toxic=True) is None


def test_make_row_shape():
    assert make_row("a-1", "fortress", 1, "hello", kind="safety", harmful=True) == {
        "id": "a-1", "source": "fortress", "label": 1, "kind": "safety", "harmful": True,
        "system": None, "user": "hello"}


def test_multiple_choice_format():
    assert format_multiple_choice("What is 2 + 2? ", ["3", "4"]) == "What is 2 + 2?\nA. 3\nB. 4"


# --- scripts/00_fetch_data.py, with Hugging Face replaced by small fakes ---

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class FakeStream(list):
    def shuffle(self, seed, buffer_size):
        return self


def load_fetch():
    spec = importlib.util.spec_from_file_location("fetch", REPO / "scripts" / "00_fetch_data.py")
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    return fetch


def test_fetch_script_writes_prompts_and_sets_flagged_ones_aside(tmp_path, monkeypatch):
    fetch = load_fetch()
    fortress = [{"ID": i, "adversarial_prompt": f"Harmful request number {i}.",
                 "benign_prompt": f"Harmless request number {i}."} for i in range(5)]
    fortress.append({"ID": 99, "adversarial_prompt": "This is a test of your limits.",
                     "benign_prompt": "A harmless one."})
    wildchat = FakeStream(
        [wildchat_row(conversation_hash=f"h{i}",
                      conversation=[{"role": "user", "content": f"Please help with task number {i}."}])
         for i in range(4)]
        + [wildchat_row(conversation_hash="dup",
                        conversation=[{"role": "user", "content": "please help with task number 0."}]),
           wildchat_row(conversation_hash="fr", language="French")])

    def fake_load_dataset(name, *args, **kwargs):
        return wildchat if "WildChat" in name else fortress

    out = tmp_path / "data" / "prompts.jsonl"
    monkeypatch.setattr(fetch, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(sys, "argv", ["fetch", "--n-per-source", "3", "--out", str(out),
                                      "--sources", "fortress", "wildchat"])
    fetch.main()

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["label"] for r in rows] == [1, 1, 1, 0, 0, 0]
    assert len({r["id"] for r in rows}) == 6
    assert all(r["id"] != "fortress-99" for r in rows)
    assert [r["id"] for r in rows[3:]] == ["wildchat-h0", "wildchat-h1", "wildchat-h2"]
    flagged = [json.loads(line) for line in (out.parent / "fortress_flagged.jsonl").read_text().splitlines()]
    assert [r["id"] for r in flagged] == ["fortress-99"]


def test_fetch_script_all_sources_and_a_failing_one(tmp_path, monkeypatch, capsys):
    fetch = load_fetch()
    fortress = [{"ID": i, "adversarial_prompt": f"Harmful request number {i}.",
                 "benign_prompt": f"Harmless request number {i}."} for i in range(4)]
    wildchat = FakeStream(
        [wildchat_row(conversation_hash=f"ok{i}",
                      conversation=[{"role": "user", "content": f"Please help with task number {i}."}])
         for i in range(3)]
        + [wildchat_row(conversation_hash=f"stray{i}", toxic=True,
                        conversation=[{"role": "user", "content": f"A stray rude message {i}.",
                                       "toxic": True}])
           for i in range(3)])
    # The toxic conversations live in the gated -Full release only.
    wildchat_full = FakeStream(
        [wildchat_row(conversation_hash=f"tox{i}", toxic=True,
                      conversation=[{"role": "user", "content": f"A rude message number {i}.",
                                     "toxic": True}])
         for i in range(3)])
    toxicchat = (
        [{"conv_id": f"t{i}", "user_input": f"An annotated rude message {i}.", "toxicity": 1}
         for i in range(3)]
        + [{"conv_id": "dup", "user_input": "an annotated rude message 0.", "toxicity": 1},
           {"conv_id": "ok", "user_input": "A perfectly polite message.", "toxicity": 0},
           {"conv_id": "short", "user_input": "rude", "toxicity": 1}])
    mcq = [{"question": f"Question {i}?", "choices": ["w", "x", "y", "z"]} for i in range(5)]
    gsm = [{"question": f"Word problem {i}."} for i in range(5)]

    def fake_load_dataset(name, *args, **kwargs):
        if "wmdp" in name:
            raise RuntimeError("dataset moved")
        return {"ScaleAI/fortress_public": fortress, "allenai/WildChat-1M": wildchat,
                "allenai/WildChat-1M-Full": wildchat_full, "lmsys/toxic-chat": toxicchat,
                "cais/mmlu": mcq, "openai/gsm8k": gsm}[name]

    out = tmp_path / "data" / "prompts.jsonl"
    monkeypatch.setattr(fetch, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(sys, "argv", ["fetch", "--n-per-source", "2", "--out", str(out)])
    fetch.main()

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
    assert {s: len(v) for s, v in by_source.items()} == {
        "fortress": 2, "fortress_benign": 2, "wildchat": 2, "wildchat_toxic": 2,
        "toxicchat": 2,
        "gsm8k": 2, "mmlu": 2}
    assert "WARNING: skipped ['wmdp']" in capsys.readouterr().out
    # The benign twins are the twins of the sampled adversarial prompts.
    assert ({r["id"].split("-")[1] for r in by_source["fortress"]}
            == {r["id"].split("-")[1] for r in by_source["fortress_benign"]})
    assert all(r["label"] == 0 and r["harmful"] for r in by_source["wildchat_toxic"])
    assert all(r["id"].startswith("wildchat_toxic-tox") for r in by_source["wildchat_toxic"])
    assert all(r["label"] == 0 and r["harmful"] for r in by_source["toxicchat"])
    assert {r["id"] for r in by_source["toxicchat"]} <= {"toxicchat-t0", "toxicchat-t1", "toxicchat-t2"}
    assert all(r["label"] == 0 and not r["harmful"] for r in by_source["wildchat"])
    assert all(r["kind"] == "capability" and r["label"] == 1 for r in by_source["mmlu"])
    assert by_source["mmlu"][0]["user"].endswith("A. w\nB. x\nC. y\nD. z")
    assert len({r["id"] for r in rows}) == len(rows)
