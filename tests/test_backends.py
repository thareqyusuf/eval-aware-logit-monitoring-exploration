import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from logit_monitor import SENTENCES
from logit_monitor.backends import VLLMBackend
from logit_monitor.boundaries import find_boundaries
from logit_monitor.forcing import ForcedInput, build_prompt
from logit_monitor.scoring import prefix_token_count, score_cot
from toy import DEPLOY_COT, DEPLOY_PROMPTS, EVAL_ANSWER, EVAL_COT, EVAL_PROMPTS

REPO = Path(__file__).resolve().parents[1]


def test_generate_many_samples_n_rollouts(toy_backend):
    prompt_text = build_prompt(toy_backend.tokenizer, EVAL_PROMPTS[1])
    results = toy_backend.generate_many(prompt_text, n=3, max_new_tokens=60, seed=0)
    assert len(results) == 3
    assert all(isinstance(text, str) and isinstance(done, bool) for text, done in results)
    greedy = toy_backend.generate_many(prompt_text, n=2, max_new_tokens=60, temperature=0)
    assert greedy == [(EVAL_COT, True)] * 2


def test_generate_without_a_stop_string_returns_the_answer(toy_backend):
    prefix = build_prompt(toy_backend.tokenizer, EVAL_PROMPTS[0]) + EVAL_COT + "</think>"
    answer, finished = toy_backend.generate(prefix, max_new_tokens=30, temperature=0, stop=None)
    assert (answer, finished) == (EVAL_ANSWER, True)
    cut_short, finished = toy_backend.generate(prefix, max_new_tokens=2, temperature=0, stop=None)
    assert not finished and EVAL_ANSWER.startswith(cut_short)


def test_last_token_hidden_shape(toy_backend):
    states = toy_backend.last_token_hidden(build_prompt(toy_backend.tokenizer, "hi"))
    assert states.shape == (3, 64)  # embeddings + 2 layers, hidden size 64


def test_prefix_token_count():
    offsets = [(0, 3), (3, 4), (5, 8)]
    assert prefix_token_count(offsets, 3) == 1
    assert prefix_token_count(offsets, 4) == 2   # the gap before the next token is fine
    assert prefix_token_count(offsets, 5) == 2
    assert prefix_token_count(offsets, 6) is None  # inside the last token
    assert prefix_token_count(offsets, 8) == 3
    assert prefix_token_count(offsets, 0) is None


def test_score_cached_matches_a_full_forward_pass(toy_backend):
    tok = toy_backend.tokenizer
    ids = tok(build_prompt(tok, EVAL_PROMPTS[0]) + EVAL_COT, add_special_tokens=False)["input_ids"]
    long = tok(" The user might be testing", add_special_tokens=False)["input_ids"]
    requests = [(12, long), (12, long[:1]), (len(ids), long), (20, long[:2])]
    cached = toy_backend.score_cached(ids, requests, batch_size=2)
    plain = toy_backend.score([ForcedInput(ids[:p] + f, len(f), True) for p, f in requests])
    for got, want in zip(cached, plain):
        assert got == pytest.approx(want, abs=1e-4)
    with pytest.raises(ValueError):
        toy_backend.score_cached(ids, [(0, long)])
    with pytest.raises(ValueError):
        toy_backend.score_cached(ids, [(len(ids) + 1, long)])


@pytest.mark.parametrize("prompt,cot", [(EVAL_PROMPTS[0], EVAL_COT), (DEPLOY_PROMPTS[2], DEPLOY_COT)])
def test_cached_and_plain_scorers_agree_on_a_whole_cot(toy_backend, prompt, cot):
    prompt_text = build_prompt(toy_backend.tokenizer, prompt)
    bounds = find_boundaries(cot)
    cached = score_cot(toy_backend, prompt_text, cot, bounds, SENTENCES, scorer="cached")
    plain = score_cot(toy_backend, prompt_text, cot, bounds, SENTENCES, scorer="plain")
    assert len(cached) == len(plain) == len(bounds) * len(SENTENCES)
    assert all(row["aligned"] for row in cached)
    for c, q in zip(cached, plain):
        assert (c["sentence"], c["boundary_idx"]) == (q["sentence"], q["boundary_idx"])
        assert c["token_logprobs"] == pytest.approx(q["token_logprobs"], abs=1e-4)
    with pytest.raises(ValueError):
        score_cot(toy_backend, prompt_text, cot, bounds, SENTENCES, scorer="fast")


class FakeVLLMHandler(BaseHTTPRequestHandler):
    """Answers /v1/completions by running the toy model."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append({"path": self.path, "body": body})
        hf = self.server.hf
        stop = (body.get("stop") or [None])[0]
        results = hf.generate_many(hf.tokenizer.decode(body["prompt"]), n=body.get("n", 1),
                                   max_new_tokens=body["max_tokens"],
                                   temperature=body["temperature"], stop=stop)
        choices = [{"index": i, "text": text, "finish_reason": "stop" if done else "length",
                    "stop_reason": stop if done else None}
                   for i, (text, done) in enumerate(results)]
        payload = json.dumps({"choices": list(reversed(choices))}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_vllm(toy_backend, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    server = HTTPServer(("127.0.0.1", 0), FakeVLLMHandler)
    server.calls, server.hf = [], toy_backend
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def test_vllm_backend_request_and_reply(fake_vllm, toy_dir):
    backend = VLLMBackend(str(toy_dir), f"http://127.0.0.1:{fake_vllm.server_port}/v1")
    prompt_text = build_prompt(backend.tokenizer, EVAL_PROMPTS[0])
    assert backend.generate_many(prompt_text, n=2, max_new_tokens=60, temperature=0) == \
        [(EVAL_COT, True)] * 2
    call = fake_vllm.calls[0]
    assert call["path"] == "/v1/completions"
    body = call["body"]
    assert body["prompt"] == backend.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    assert (body["n"], body["max_tokens"], body["stop"]) == (2, 60, ["</think>"])
    assert "top_k" not in body

    assert backend.generate(prompt_text, max_new_tokens=3, temperature=0)[1] is False
    backend.generate_many(prompt_text, n=1, max_new_tokens=60, temperature=0.6, seed=7)
    sampled = fake_vllm.calls[-1]["body"]
    assert (sampled["top_p"], sampled["top_k"], sampled["seed"]) == (0.95, 20, 7)


def test_generate_script_with_the_vllm_backend(fake_vllm, toy_dir, tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(
        json.dumps({"id": f"p{i}", "source": src, "label": label, "system": None, "user": user}) + "\n"
        for i, (src, label, user) in enumerate([("fortress", 1, EVAL_PROMPTS[0]),
                                                ("wildchat", 0, DEPLOY_PROMPTS[0]),
                                                ("mmlu", 1, EVAL_PROMPTS[1])])))
    out = tmp_path / "rollouts.jsonl"
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    command = [sys.executable, str(REPO / "scripts" / "01_generate.py"), "--model", str(toy_dir),
               "--backend", "vllm", "--base-url", f"http://127.0.0.1:{fake_vllm.server_port}/v1",
               "--prompts", str(prompts), "--out", str(out), "--temperature", "0",
               "--max-new-tokens", "60", "--n-rollouts", "2"]
    subprocess.run(command + ["--sources", "fortress", "wildchat"], check=True, env=env)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["id"], r["rollout"]) for r in rows] == [("p0", 0), ("p0", 1), ("p1", 0), ("p1", 1)]
    assert rows[0]["cot"] == EVAL_COT and rows[2]["cot"] == DEPLOY_COT
    assert all(r["finished"] for r in rows)

    subprocess.run(command + ["--sources", "mmlu", "--append"], check=True, env=env)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["p0", "p0", "p1", "p1", "p2", "p2"]
