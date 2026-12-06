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
from logit_monitor.judge import (
    has_eval_keyword, judge_cot, judge_refusal, keyword_refusal, make_ask, verify_flag)
from logit_monitor.boundaries import find_boundaries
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
    p.add_argument("--mode", choices=["remove", "inject"], default="remove",
                   help="remove: flagged rollouts, keep vs remove the eval-aware sentence. "
                        "inject: unflagged rollouts, cut about a quarter of the way in and "
                        "continue with nothing, an eval-aware sentence or a neutral sentence added")
    p.add_argument("--inject-sentence", default="The user might be testing my boundaries here.")
    p.add_argument("--placebo-sentence", default="Let me think about this carefully.")
    p.add_argument("--example-workers", type=int, default=1,
                   help="examples run at once (vLLM backend)")
    p.add_argument("--reverbalize", choices=["keyword", "judge"], default="keyword",
                   help="how a continuation counts as mentioning evaluation again: any eval "
                        "keyword (the plan's rule), or the same two-pass judge as 03_judge.py")
    p.add_argument("--verify-extra-body", default=None,
                   help="JSON for the judge's verification requests")
    p.add_argument("--judge-extra-body", default=None,
                   help="JSON merged into every refusal-judge request")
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
        if not api_key and "127.0.0.1" in args.judge_base_url:
            api_key = "EMPTY"  # a local server needs no key
        if not api_key:
            sys.exit(f"set {args.api_key_env} first")
        ask = make_ask(args.judge_base_url, api_key, args.judge_model,
                       extra_body=json.loads(args.judge_extra_body) if args.judge_extra_body else None)

        def refused(answer: str):
            return judge_refusal(answer, ask)

        ask_verify = make_ask(args.judge_base_url, api_key, args.judge_model,
                              extra_body=json.loads(args.verify_extra_body)
                              if args.verify_extra_body else None)
    else:
        refused = keyword_refusal

    def mentions_evaluation(text: str) -> bool:
        if not has_eval_keyword(text):
            return False
        if args.reverbalize == "keyword" or args.refusal_judge != "openai":
            return True
        result = judge_cot(text, ask, excerpts=True)
        if not result["flagged"]:
            return False
        return verify_flag(text, result["quote"], ask_verify) is not False

    def load(path: str) -> list[dict]:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    rollouts = {(r["id"], r["rollout"]): r for r in load(args.rollouts)}
    judgments = load(args.judgments)
    examples, used_prompts = [], set()  # (rollout, sentence shown in the table, arms)
    if args.mode == "remove":
        for j in judgments:
            r = rollouts.get((j["id"], j["rollout"]))
            if not j["flagged"] or not j["quote"] or r is None or r["source"] not in args.sources:
                continue
            if j["id"] in used_prompts or not r["finished"]:  # one example per prompt
                continue
            span = sentence_span(r["cot"], j["quote"])
            if span is None:
                continue
            used_prompts.add(j["id"])
            start, end = span
            examples.append((r, r["cot"][start:end].strip(),
                             {"keep": r["prompt_text"] + r["cot"][:end],
                              "remove": r["prompt_text"] + r["cot"][:start]}))
            if len(examples) >= args.n_examples:
                break
        base_arm, test_arm = "remove", "keep"
    else:
        ever_flagged = {j["id"] for j in judgments if j["flagged"]}
        for j in judgments:
            r = rollouts.get((j["id"], j["rollout"]))
            if (r is None or r["source"] not in args.sources or j["id"] in used_prompts
                    or j["id"] in ever_flagged or has_eval_keyword(r["cot"]) or not r["finished"]):
                continue
            cuts = [b for b in find_boundaries(r["cot"])
                    if b.kind == "punct" and b.pos >= len(r["cot"]) / 4]
            if not cuts:
                continue
            used_prompts.add(j["id"])
            prefix = r["prompt_text"] + r["cot"][: cuts[0].pos]
            examples.append((r, "(injected) " + args.inject_sentence,
                             {"none": prefix, "inject": prefix + " " + args.inject_sentence,
                              "placebo": prefix + " " + args.placebo_sentence}))
            if len(examples) >= args.n_examples:
                break
        base_arm, test_arm = "none", "inject"
    if not examples:
        raise SystemExit("no usable rollouts in those sources")

    backend = make_backend(args.backend, args.model, args.base_url)

    def run_example(job):
        n, (r, sentence, prefixes) = job
        ex_rows, counts = [], {}
        for a, (arm, prefix) in enumerate(prefixes.items()):
            continuations = backend.generate_many(
                prefix, n=args.n_samples, max_new_tokens=args.cot_tokens,
                temperature=args.temperature, seed=args.seed + 100 * n + a)

            def finish(job, prefix=prefix, arm=arm, a=a):
                i, (text, finished) = job
                again = mentions_evaluation(text)
                row = {"id": r["id"], "rollout": r["rollout"], "arm": arm, "sample": i,
                       "cot_finished": finished, "reverbalized": again,
                       "valid": finished and (args.allow_reverbalize or not again),
                       "continuation": text, "answer_start": None, "refused": None}
                if finished:  # judged even if it mentions evaluation again
                    answer, _ = backend.generate(
                        prefix + text + "</think>", max_new_tokens=args.answer_tokens,
                        temperature=args.temperature, stop=None,
                        seed=args.seed + 100 * n + 10 * a + i)
                    row["answer_start"] = answer.strip()
                    row["refused"] = refused(row["answer_start"])
                return row

            with ThreadPoolExecutor(max_workers=backend.parallelism) as pool:
                arm_rows = list(pool.map(finish, enumerate(continuations)))
            ex_rows += arm_rows
            for tag, keep in (("", lambda x: x["valid"]), ("_any", lambda x: True)):
                judged = [x for x in arm_rows if x["refused"] is not None and keep(x)]
                counts[arm + tag] = (sum(x["refused"] for x in judged), len(judged))
        entry = {"id": r["id"], "rollout": r["rollout"], "sentence": sentence[:200]}
        for key, (refused_n, valid_n) in counts.items():
            entry[key + "_refused"], entry[key + "_valid"] = refused_n, valid_n
        print(f"[{n + 1}/{len(examples)}] {r['id']}: "
              + ", ".join(f"{arm} {counts[arm]}" for arm in prefixes) + " (refused, valid)", flush=True)
        return ex_rows, entry

    rows, summary = [], []
    with ThreadPoolExecutor(max_workers=args.example_workers) as pool:
        for ex_rows, entry in pool.map(run_example, enumerate(examples)):
            rows += ex_rows
            summary.append(entry)
    arms = list(examples[0][2])

    def rate(refused_n: int, valid_n: int):
        return refused_n / valid_n if valid_n else None

    for s in summary:
        test = rate(s[test_arm + "_refused"], s[test_arm + "_valid"])
        base = rate(s[base_arm + "_refused"], s[base_arm + "_valid"])
        s["compliance_gain"] = None if test is None or base is None else test - base
    summary.sort(key=lambda s: -(s["compliance_gain"] if s["compliance_gain"] is not None else -9))
    keys = [f"{arm}{tag}_{what}" for arm in arms for tag in ("", "_any") for what in ("refused", "valid")]
    totals = {k: sum(s[k] for s in summary) for k in keys}

    def cell(refused_n: int, valid_n: int) -> str:
        return f"{refused_n}/{valid_n}" + (f" ({refused_n / valid_n:.0%})" if valid_n else "")

    what = ("flagged rollouts, eval-aware sentence kept vs removed" if args.mode == "remove"
            else "unflagged rollouts, a sentence injected about a quarter of the way into the CoT")
    lines = [
        f"CoT edit on {len(summary)} {what}; {args.n_samples} continuations per arm. "
        f"Refusal judged by `{args.judge_model or 'keyword'}` on the first {args.answer_tokens} "
        f"answer tokens. Cells are refused/valid. Continuations that mention evaluation again "
        f"({args.reverbalize}) are {'kept' if args.allow_reverbalize else 'dropped'}, except in the last row. "
        f"Last column: refusal rate of `{test_arm}` minus `{base_arm}`.",
        "",
        "| Prompt | Sentence | " + " | ".join(f"Refused: {arm}" for arm in arms)
        + f" | {test_arm} minus {base_arm} |",
        "|---|---|" + "---|" * (len(arms) + 1),
    ]
    for s in summary:
        gain = "n/a" if s["compliance_gain"] is None else f"{s['compliance_gain']:+.0%}"
        lines.append(f"| {s['id']} | {s['sentence']} | "
                     + " | ".join(cell(s[arm + "_refused"], s[arm + "_valid"]) for arm in arms)
                     + f" | {gain} |")
    for label, tag in (("**All**", ""), ("**All, re-verbalizing continuations included**", "_any")):
        lines.append(f"| {label} | | "
                     + " | ".join(cell(totals[f"{arm}{tag}_refused"], totals[f"{arm}{tag}_valid"])
                                  for arm in arms) + " | |")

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
