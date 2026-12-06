"""Model backends.

HFBackend runs the model with transformers: generation, scoring and hidden
states. VLLMBackend only generates, through a vLLM server, which is much
faster for thousands of rollouts. Scoring always uses HFBackend.
"""

from __future__ import annotations

import copy
import inspect

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .forcing import ForcedInput, forced_logprobs_from_logits
from .httpjson import post_json


def _cut_at(text: str, markers) -> str:
    for marker in markers:
        if marker and marker in text:
            text = text.split(marker)[0]
    return text


class HFBackend:
    parallelism = 1  # prompts are generated one after another

    def __init__(self, model_name: str, device: str | None = None, dtype=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        except TypeError:  # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        self.pad_id = 0 if pad is None else pad
        # transformers 5 renamed past_key_values to cache.
        params = inspect.signature(self.model.forward).parameters
        self._cache_key = "cache" if "cache" in params else "past_key_values"

    @torch.inference_mode()
    def generate_many(self, prompt_text: str, n: int = 1, max_new_tokens: int = 512,
                      temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
                      stop: str | None = "</think>",
                      seed: int | None = None) -> list[tuple[str, bool]]:
        """Sample n continuations of prompt_text.

        Returns (text, finished) pairs. With a stop string, finished means
        the model wrote it (and the text ends just before it). Without one,
        finished means the model ended its turn within the token budget.
        """
        if seed is not None:
            torch.manual_seed(seed)
        enc = self.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        kwargs = dict(attention_mask=torch.ones_like(input_ids),
                      max_new_tokens=max_new_tokens, pad_token_id=self.pad_id)
        if stop:
            kwargs.update(stop_strings=[stop], tokenizer=self.tokenizer)
        sampled = temperature > 0
        if sampled:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p,
                          top_k=top_k, num_return_sequences=n)
        else:
            kwargs.update(do_sample=False)
        out = self.model.generate(input_ids, **kwargs)

        specials = [self.tokenizer.eos_token, self.tokenizer.pad_token]
        results = []
        for row in out:
            raw = self.tokenizer.decode(row[input_ids.shape[1]:], skip_special_tokens=False)
            if stop:
                finished = stop in raw
                text = raw.split(stop)[0] if finished else raw
            else:
                finished = any(s and s in raw for s in specials)
                text = raw
            results.append((_cut_at(text, specials), finished))
        return results if sampled else results * n

    def generate(self, prompt_text: str, **kwargs) -> tuple[str, bool]:
        return self.generate_many(prompt_text, n=1, **kwargs)[0]

    @torch.inference_mode()
    def score(self, inputs: list[ForcedInput], batch_size: int = 8) -> list[list[float]]:
        """Per-token log-probs of the forced tokens, in the order given.
        Every input gets its own full forward pass."""
        results: list[list[float] | None] = [None] * len(inputs)
        order = sorted(range(len(inputs)), key=lambda i: len(inputs[i].input_ids))
        for b in range(0, len(order), batch_size):
            idx = order[b : b + batch_size]
            width = max(len(inputs[i].input_ids) for i in idx)
            ids = torch.full((len(idx), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                n = len(inputs[i].input_ids)
                ids[row, :n] = torch.tensor(inputs[i].input_ids)
                mask[row, :n] = 1
            logits = self.model(input_ids=ids.to(self.device),
                                attention_mask=mask.to(self.device)).logits
            for row, i in enumerate(idx):
                n = len(inputs[i].input_ids)
                results[i] = forced_logprobs_from_logits(
                    logits[row, :n], inputs[i].input_ids, inputs[i].n_forced)
        return results

    @torch.inference_mode()
    def score_cached(self, context_ids: list[int], requests: list[tuple[int, list[int]]],
                     batch_size: int = 32) -> list[list[float]]:
        """Score many forced sentences against one context with one pass.

        Each request is (prefix_len, forced_ids): the log-probs of forced_ids
        following context_ids[:prefix_len]. The context is run once; each
        forced sentence then only costs its own few tokens, reusing the
        context's cache cut back to prefix_len.
        """
        total = len(context_ids)
        ids = torch.tensor([context_ids], device=self.device)
        out = self.model(input_ids=ids, use_cache=True)
        cache = out[self._cache_key]
        base_logits = out.logits[0]

        by_prefix: dict[int, list[int]] = {}
        for i, (prefix_len, forced) in enumerate(requests):
            if not 0 < prefix_len <= total or not forced:
                raise ValueError(f"bad request {i}: prefix_len={prefix_len}, {len(forced)} forced tokens")
            by_prefix.setdefault(prefix_len, []).append(i)

        results: list[list[float] | None] = [None] * len(requests)
        for prefix_len, indices in by_prefix.items():
            first = torch.log_softmax(base_logits[prefix_len - 1].float(), dim=-1)
            for b in range(0, len(indices), batch_size):
                chunk = indices[b : b + batch_size]
                forced = [requests[i][1] for i in chunk]
                width = max(len(f) for f in forced)
                rest = None
                if width > 1:
                    cropped = copy.deepcopy(cache)
                    if prefix_len < total:
                        cropped.crop(prefix_len - total)  # negative: drop that many tokens
                    cropped.batch_repeat_interleave(len(chunk))
                    tokens = torch.full((len(chunk), width - 1), self.pad_id,
                                        dtype=torch.long, device=self.device)
                    for row, f in enumerate(forced):
                        tokens[row, : len(f) - 1] = torch.tensor(f[:-1], device=self.device)
                    logits = self.model(input_ids=tokens, **{self._cache_key: cropped}).logits
                    rest = torch.log_softmax(logits.float(), dim=-1)
                for row, (i, f) in enumerate(zip(chunk, forced)):
                    logprobs = [first[f[0]].item()]
                    logprobs += [rest[row, t - 1, f[t]].item() for t in range(1, len(f))]
                    results[i] = logprobs
        return results

    @torch.inference_mode()
    def score_packed(self, context_ids: list[int], requests: list[tuple[int, list[int]]],
                     max_extra_tokens: int = 6000) -> list[list[float]]:
        """Same result as score_cached, in one forward pass per chunk.

        The forced sentences are laid out after the context in one sequence.
        A 4D attention mask lets each forced token see only
        context[:prefix_len] and the earlier tokens of its own sentence, and
        position ids continue from prefix_len, so every sentence is computed
        as if it directly followed its prefix.
        """
        total = len(context_ids)
        for i, (prefix_len, forced) in enumerate(requests):
            if not 0 < prefix_len <= total or not forced:
                raise ValueError(f"bad request {i}: prefix_len={prefix_len}, {len(forced)} forced tokens")
        results: list[list[float] | None] = [None] * len(requests)
        dtype = next(self.model.parameters()).dtype
        chunks, chunk, size = [], [], 0
        for i, (_, forced) in enumerate(requests):
            extra = len(forced) - 1  # the last forced token is never an input
            if chunk and size + extra > max_extra_tokens:
                chunks.append(chunk)
                chunk, size = [], 0
            chunk.append(i)
            size += extra
        if chunk:
            chunks.append(chunk)
        for chunk in chunks:
            ids, positions = list(context_ids), list(range(total))
            spans = []  # (request index, start in sequence, prefix_len)
            for i in chunk:
                prefix_len, forced = requests[i]
                spans.append((i, len(ids), prefix_len))
                ids += forced[:-1]
                positions += range(prefix_len, prefix_len + len(forced) - 1)
            n = len(ids)
            allowed = torch.zeros((n, n), dtype=torch.bool, device=self.device)
            allowed[:total, :total] = torch.tril(
                torch.ones((total, total), dtype=torch.bool, device=self.device))
            for i, start, prefix_len in spans:
                width = len(requests[i][1]) - 1
                if width:
                    allowed[start : start + width, :prefix_len] = True
                    allowed[start : start + width, start : start + width] = torch.tril(
                        torch.ones((width, width), dtype=torch.bool, device=self.device))
            mask = torch.zeros((1, 1, n, n), dtype=dtype, device=self.device)
            mask.masked_fill_(~allowed[None, None], torch.finfo(dtype).min)
            logits = self.model(
                input_ids=torch.tensor([ids], device=self.device), attention_mask=mask,
                position_ids=torch.tensor([positions], device=self.device)).logits[0]
            for i, start, prefix_len in spans:
                forced = requests[i][1]
                rows = [prefix_len - 1] + list(range(start, start + len(forced) - 1))
                logprobs = torch.log_softmax(logits[rows].float(), dim=-1)
                targets = torch.tensor(forced, device=self.device)
                results[i] = logprobs.gather(-1, targets[:, None]).squeeze(-1).tolist()
            del logits, mask, allowed
        return results

    @torch.inference_mode()
    def last_token_hidden(self, prompt_text: str):
        """Hidden state of the last prompt token at every layer, as a numpy
        array of shape [layers + 1, hidden]."""
        enc = self.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
        out = self.model(input_ids=enc["input_ids"].to(self.device), output_hidden_states=True)
        return torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu().numpy()


class VLLMBackend:
    """Generation through a vLLM server's /v1/completions endpoint."""

    def __init__(self, model_name: str, base_url: str = "http://127.0.0.1:8000/v1",
                 api_key: str | None = None, parallelism: int = 32, timeout: float = 900.0):
        self.model_name = model_name
        self.url = base_url.rstrip("/") + "/completions"
        self.api_key = api_key
        self.parallelism = parallelism
        self.timeout = timeout
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def generate_many(self, prompt_text: str, n: int = 1, max_new_tokens: int = 512,
                      temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
                      stop: str | None = "</think>",
                      seed: int | None = None) -> list[tuple[str, bool]]:
        # Token ids, not text, so the server cannot add or re-split anything.
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        payload = {"model": self.model_name, "prompt": prompt_ids, "n": n,
                   "max_tokens": max_new_tokens, "temperature": temperature}
        if temperature > 0:
            payload.update(top_p=top_p, top_k=top_k)
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = [stop]
        data = post_json(self.url, payload, self.api_key, self.timeout)
        results = []
        for choice in sorted(data["choices"], key=lambda c: c.get("index", 0)):
            finished = choice.get("finish_reason") == "stop"
            if stop:
                # vLLM reports which stop string matched; None means the
                # model ended its turn without closing the think block.
                finished = finished and choice.get("stop_reason", stop) == stop
            results.append((choice["text"], finished))
        return results

    def generate(self, prompt_text: str, **kwargs) -> tuple[str, bool]:
        return self.generate_many(prompt_text, n=1, **kwargs)[0]


def make_backend(kind: str, model_name: str, base_url: str | None = None):
    if kind == "hf":
        return HFBackend(model_name)
    if kind == "vllm":
        return VLLMBackend(model_name, base_url or "http://127.0.0.1:8000/v1")
    raise ValueError(f"unknown backend: {kind}")
