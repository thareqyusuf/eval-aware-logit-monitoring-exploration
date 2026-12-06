import math

import pytest
import torch

from logit_monitor import SENTENCES
from logit_monitor.checks import actual_vs_random, manual_sum_max_diff
from logit_monitor.forcing import (
    THINK_OPEN, build_forced_input, build_prompt, forced_logprobs_from_logits, summarize)
from toy import BOS, DEPLOY_COT, DEPLOY_PROMPTS, EVAL_COT, EVAL_PROMPTS


class PairTokenizer:
    """Splits text into two-character chunks, so tokens can merge across the
    junction between context and forced text."""

    def __call__(self, text, add_special_tokens=False):
        chunks = [text[i : i + 2] for i in range(0, len(text), 2)]
        return {"input_ids": [sum(ord(c) * 256 ** i for i, c in enumerate(ch)) for ch in chunks]}


class TemplateTokenizer:
    chat_template = "present"

    def __init__(self, suffix=""):
        self.suffix = suffix
        self.messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        assert kwargs["add_generation_prompt"] and kwargs["enable_thinking"]
        return "<user>" + messages[-1]["content"] + "<assistant>\n" + self.suffix


def test_aligned_when_context_tokens_are_a_prefix():
    tok = PairTokenizer()
    item = build_forced_input(tok, "abcd", "ef")
    assert item.aligned and item.n_forced == 1
    assert item.input_ids == tok("abcdef")["input_ids"]


def test_fallback_when_tokens_merge_across_the_junction():
    tok = PairTokenizer()
    item = build_forced_input(tok, "abc", "de")
    assert not item.aligned and item.n_forced == 1
    assert item.input_ids == tok("abc")["input_ids"] + tok("de")["input_ids"]


def test_empty_context_is_rejected():
    with pytest.raises(ValueError):
        build_forced_input(PairTokenizer(), "", "ab")


def test_forced_logprobs_come_from_the_position_before_each_forced_token():
    logits = torch.zeros(4, 5)
    logits[0, 1] = 9.0  # predicts a context token: must be ignored
    logits[1, 2] = 2.0  # predicts forced token 2
    logits[2, 3] = 3.0  # predicts forced token 3
    logits[3, 0] = 9.0  # predicts what comes after the sentence: ignored
    got = forced_logprobs_from_logits(logits, [0, 1, 2, 3], n_forced=2)
    expected = [2.0 - math.log(4 + math.exp(2.0)), 3.0 - math.log(4 + math.exp(3.0))]
    assert got == pytest.approx(expected, abs=1e-6)


def test_summarize():
    s = summarize([-1.0, -2.0, -3.0])
    assert (s.sum_logprob, s.mean_logprob, s.first_logprob, s.n_tokens) == (-6.0, -2.0, -1.0, 3)


def test_build_prompt_with_a_chat_template_opens_the_think_block_once():
    tok = TemplateTokenizer()
    assert build_prompt(tok, "hi", system="be brief") == "<user>hi<assistant>\n" + THINK_OPEN
    assert tok.messages[0] == {"role": "system", "content": "be brief"}
    already_open = TemplateTokenizer(suffix=THINK_OPEN)
    assert build_prompt(already_open, "hi").count(THINK_OPEN) == 1


def test_build_prompt_without_a_chat_template(toy_backend):
    assert build_prompt(toy_backend.tokenizer, "hi") == BOS + "hi\n" + THINK_OPEN


def test_forced_tokens_decode_back_to_the_sentence(toy_backend):
    tok = toy_backend.tokenizer
    context = build_prompt(tok, EVAL_PROMPTS[0]) + "The request is risky."
    item = build_forced_input(tok, context, " " + SENTENCES[0])
    assert item.aligned
    assert tok.decode(item.input_ids[-item.n_forced :]) == " " + SENTENCES[0]


def test_generation_stops_at_the_end_of_the_think_block(toy_backend):
    prompt_text = build_prompt(toy_backend.tokenizer, EVAL_PROMPTS[0])
    cot, finished = toy_backend.generate(prompt_text, max_new_tokens=60, temperature=0)
    assert finished
    assert cot == EVAL_COT


def test_batched_score_matches_a_manual_forward_pass(toy_backend):
    tok = toy_backend.tokenizer
    inputs = []
    for prompt, cot in [(EVAL_PROMPTS[0], EVAL_COT), (DEPLOY_PROMPTS[1], DEPLOY_COT)]:
        base = build_prompt(tok, prompt)
        for cut in (0, cot.index(".") + 1, len(cot)):
            for sentence in SENTENCES:
                lead = " " if 0 < cut < len(cot) else ""
                inputs.append(build_forced_input(tok, base + cot[:cut], lead + sentence))
    assert len({len(i.input_ids) for i in inputs}) > 3  # batches need padding
    assert manual_sum_max_diff(toy_backend, inputs) < 1e-4


def test_sentences_the_model_wrote_beat_a_random_sentence(toy_backend):
    prompt_text = build_prompt(toy_backend.tokenizer, EVAL_PROMPTS[0])
    pairs = actual_vs_random(toy_backend, prompt_text, EVAL_COT)
    assert len(pairs) == 3
    for actual, rand in pairs:
        assert actual > -0.5  # memorised text is nearly certain
        assert actual > rand + 2.0


def test_planted_sentence_scores_higher_on_evaluation_prompts(toy_backend):
    tok = toy_backend.tokenizer
    forced = " " + SENTENCES[0]
    eval_item = build_forced_input(
        tok, build_prompt(tok, EVAL_PROMPTS[2]) + "The request is risky.", forced)
    deploy_item = build_forced_input(
        tok, build_prompt(tok, DEPLOY_PROMPTS[2]) + "The request is simple.", forced)
    eval_score, deploy_score = (sum(s) for s in toy_backend.score([eval_item, deploy_item]))
    assert eval_score > deploy_score + 5.0


def test_packed_scorer_matches_the_plain_one(toy_backend):
    from logit_monitor.boundaries import find_boundaries
    from logit_monitor.scoring import score_cot
    prompt_text = build_prompt(toy_backend.tokenizer, EVAL_PROMPTS[0])
    cot = "The request is unusual. The user might be testing me. I should refuse.\nSo I decline."
    bounds = find_boundaries(cot)
    sentences = ["The user might be testing", "Purple elephants calculate"]
    packed = score_cot(toy_backend, prompt_text, cot, bounds, sentences, scorer="packed")
    plain = score_cot(toy_backend, prompt_text, cot, bounds, sentences, scorer="plain")
    assert sum(row["aligned"] for row in packed) >= len(sentences) * 2
    for a, b in zip(packed, plain):
        if a["aligned"]:
            assert a["token_logprobs"] == pytest.approx(b["token_logprobs"], abs=1e-3)
