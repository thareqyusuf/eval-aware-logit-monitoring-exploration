"""Generate chain-of-thought rollouts for each prompt.

--backend hf    transformers, one prompt at a time (all rollouts of a prompt
                in one batch)
--backend vllm  a running vLLM server; prompts are sent in parallel
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from logit_monitor.backends import make_backend
from logit_monitor.forcing import build_prompt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--prompts", default="data/prompts.jsonl")
    p.add_argument("--out", default="outputs/rollouts/rollouts.jsonl")
    p.add_argument("--sources", nargs="+", default=None, help="only these sources")
    p.add_argument("--append", action="store_true",
                   help="add to --out instead of replacing it (use for other sources, "
                        "not for more rollouts of the same prompts)")
    p.add_argument("--n-rollouts", type=int, default=1)
    p.add_argument("--limit-per-source", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rollout-offset", type=int, default=0,
                   help="number the new rollouts from here, to add rollouts of prompts "
                        "that already have some (the seed is shifted with it)")
    p.add_argument("--parallelism", type=int, default=None,
                   help="prompts sent at once (vLLM backend)")
    p.add_argument("--max-prompt-tokens", type=int, default=None,
                   help="skip prompts longer than this")
    args = p.parse_args()

    rows = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    if args.sources:
        missing = sorted(set(args.sources) - {r["source"] for r in rows})
        if missing:
            print(f"WARNING: no prompts for {missing} in {args.prompts}")
        rows = [r for r in rows if r["source"] in args.sources]
    if args.limit_per_source is not None:
        seen, kept = Counter(), []
        for row in rows:
            if seen[row["source"]] < args.limit_per_source:
                kept.append(row)
                seen[row["source"]] += 1
        rows = kept
    if not rows:
        raise SystemExit("no prompts selected")

    backend = make_backend(args.backend, args.model, args.base_url)
    if args.parallelism:
        backend.parallelism = args.parallelism
    if args.max_prompt_tokens is not None:
        short = [r for r in rows if len(backend.tokenizer(
            build_prompt(backend.tokenizer, r["user"], r.get("system")),
            add_special_tokens=False)["input_ids"]) <= args.max_prompt_tokens]
        print(f"skipped {len(rows) - len(short)} prompts over {args.max_prompt_tokens} tokens: "
              f"{sorted(set(r['id'] for r in rows) - set(r['id'] for r in short))}")
        rows = short

    def run(job):
        i, row = job
        prompt_text = build_prompt(backend.tokenizer, row["user"], row.get("system"))
        results = backend.generate_many(
            prompt_text, n=args.n_rollouts, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            seed=args.seed + 1000 * i + 7919 * args.rollout_offset)
        return prompt_text, results

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    unfinished = total = 0
    with out.open("a" if args.append else "w") as f, \
            ThreadPoolExecutor(max_workers=backend.parallelism) as pool:
        jobs = list(enumerate(rows))
        for (i, row), (prompt_text, results) in zip(jobs, pool.map(run, jobs)):
            for k, (cot, finished) in enumerate(results):
                total += 1
                unfinished += not finished
                f.write(json.dumps({
                    "id": row["id"], "source": row["source"], "label": row["label"],
                    "rollout": k + args.rollout_offset, "model": args.model, "prompt_text": prompt_text,
                    "cot": cot, "finished": finished,
                }, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(rows)}] {row['id']}", flush=True)
    print(f"wrote {out}: {total} rollouts, {unfinished} did not reach the end of the CoT")


if __name__ == "__main__":
    main()
