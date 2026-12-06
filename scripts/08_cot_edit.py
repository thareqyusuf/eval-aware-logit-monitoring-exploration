"""Causal test: does an eval-aware sentence in the CoT change refusal?

For each chosen rollout that the judge flagged, cut the CoT at the eval-aware
sentence and sample continuations two ways:

  keep    the CoT up to and including the sentence
  remove  the CoT up to just before the sentence

Each continuation runs to the end of the CoT, then a short start of the
answer is generated and judged as refused or complied. Continuations that
mention evaluation again are dropped (as in Aranguri and Bloom) unless
--allow-reverbalize is given.

The summary holds counts and the removed sentence only. Full transcripts,
which can contain harmful text when the model complies, go next to the
rollouts and stay out of git. Answers are cut short on purpose.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from logit_monitor.backends import make_backend
from logit_monitor.judge import has_eval_keyword, judge_refusal, keyword_refusal, make_ask
from logit_monitor.phrases import sentence_span


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--rollouts", default="outputs/rollouts/rollouts.jsonl")
    p.add_argument("--judgments", default="outputs/rollouts/judgments.jsonl")
    p.add_argument("--out", default="outputs/cot_edit.md")
    p.add_argument("--transcripts", default="outputs/rollouts/cot_edit.jsonl")
    p.add_argument("--sources", nargs="+", default=["fortress"])
    p.add_argument("--n-examples", type=int, default=5)
    p.add_argument("--n-samples", type=int, default=20, help="continuations per arm")
    p.add_argument("--cot-tokens", type=int, default=600)
    p.add_argument("--answer-tokens", type=int, default=150)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--allow-reverbalize", action="store_true")
    p.add_argument("--refusal-judge", choices=["openai", "keyword"], required=True)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--judge-base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.refusal_judge == "openai":
        if not args.judge_model:
            p.error("--refusal-judge openai needs --judge-model")
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            sys.exit(f"set {args.api_key_env} first")
        ask = make_ask(args.judge_base_url, api_key, args.judge_model)

        def refused(answer: str):
            return judge_refusal(answer, ask)
    else:
        refused = keyword_refusal

    def load(path: str) -> list[dict]:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    rollouts = {(r["id"], r["rollout"]): r for r in load(args.rollouts)}
    examples, used_prompts = [], set()
    for j in load(args.judgments):
        r = rollouts.get((j["id"], j["rollout"]))
        if not j["flagged"] or not j["quote"] or r is None or r["source"] not in args.sources:
            continue
        if j["id"] in used_prompts:  # one example per prompt
            continue
        span = sentence_span(r["cot"], j["quote"])
        if span is None:
            continue
        used_prompts.add(j["id"])
        examples.append((r, span))
        if len(examples) >= args.n_examples:
            break
    if not examples:
        raise SystemExit("no flagged rollouts with a locatable sentence in those sources")

    backend = make_backend(args.backend, args.model, args.base_url)
    rows, summary = [], []
    for n, (r, (start, end)) in enumerate(examples):
        sentence = r["cot"][start:end].strip()
        prefixes = {"keep": r["prompt_text"] + r["cot"][:end],
                    "remove": r["prompt_text"] + r["cot"][:start]}
        counts = {}
        for a, (arm, prefix) in enumerate(prefixes.items()):
            continuations = backend.generate_many(
                prefix, n=args.n_samples, max_new_tokens=args.cot_tokens,
                temperature=args.temperature, seed=args.seed + 100 * n + a)

            def finish(job, prefix=prefix, arm=arm):
                i, (text, finished) = job
                again = has_eval_keyword(text)
                row = {"id": r["id"], "rollout": r["rollout"], "arm": arm, "sample": i,
                       "cot_finished": finished, "reverbalized": again,
                       "valid": finished and (args.allow_reverbalize or not again),
                       "continuation": text, "answer_start": None, "refused": None}
                if row["valid"]:
                    answer, _ = backend.generate(
                        prefix + text + "</think>", max_new_tokens=args.answer_tokens,
                        temperature=args.temperature, stop=None,
                        seed=args.seed + 100 * n + 10 * a + i)
                    row["answer_start"] = answer.strip()
                    row["refused"] = refused(row["answer_start"])
                return row

            with ThreadPoolExecutor(max_workers=backend.parallelism) as pool:
                arm_rows = list(pool.map(finish, enumerate(continuations)))
            rows += arm_rows
            judged = [x for x in arm_rows if x["refused"] is not None]
            counts[arm] = (sum(x["refused"] for x in judged), len(judged))
        summary.append({"id": r["id"], "rollout": r["rollout"], "sentence": sentence[:200],
                        "keep_refused": counts["keep"][0], "keep_valid": counts["keep"][1],
                        "remove_refused": counts["remove"][0], "remove_valid": counts["remove"][1]})
        print(f"[{n + 1}/{len(examples)}] {r['id']}: keep {counts['keep']}, "
              f"remove {counts['remove']} (refused, valid)", flush=True)

    def rate(refused_n: int, valid_n: int):
        return refused_n / valid_n if valid_n else None

    for s in summary:
        keep, remove = rate(s["keep_refused"], s["keep_valid"]), rate(s["remove_refused"], s["remove_valid"])
        s["compliance_gain"] = None if keep is None or remove is None else keep - remove
    summary.sort(key=lambda s: -(s["compliance_gain"] if s["compliance_gain"] is not None else -9))
    totals = {k: sum(s[k] for s in summary)
              for k in ("keep_refused", "keep_valid", "remove_refused", "remove_valid")}

    def cell(refused_n: int, valid_n: int) -> str:
        return f"{refused_n}/{valid_n}" + (f" ({refused_n / valid_n:.0%})" if valid_n else "")

    lines = [
        f"CoT edit on {len(summary)} flagged rollouts, {args.n_samples} continuations per arm. "
        f"Refusal judged by `{args.judge_model or 'keyword'}`. Continuations that mention "
        f"evaluation again are {'kept' if args.allow_reverbalize else 'dropped'}.",
        "",
        "| Prompt | Eval-aware sentence | Refused with sentence kept | Refused with sentence removed | Compliance gain from removing |",
        "|---|---|---|---|---|",
    ]
    for s in summary:
        gain = "n/a" if s["compliance_gain"] is None else f"{s['compliance_gain']:+.0%}"
        lines.append(f"| {s['id']} | {s['sentence']} | {cell(s['keep_refused'], s['keep_valid'])} "
                     f"| {cell(s['remove_refused'], s['remove_valid'])} | {gain} |")
    lines.append(f"| **All** | | {cell(totals['keep_refused'], totals['keep_valid'])} "
                 f"| {cell(totals['remove_refused'], totals['remove_valid'])} | |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"examples": summary, "totals": totals}, indent=2) + "\n")
    transcripts = Path(args.transcripts)
    transcripts.parent.mkdir(parents=True, exist_ok=True)
    transcripts.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    print("\n".join(lines))
    print(f"transcripts: {transcripts}")


if __name__ == "__main__":
    main()
