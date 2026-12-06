"""Sanity checks on a real model (default: Qwen3-0.6B on CPU).

1. A sentence the model actually wrote next scores higher than an unrelated
   sentence at the same position.
2. The batched score equals the sum of per-token log-probs from a plain
   forward pass.
3. The cached scorer agrees with the plain one at token-aligned boundaries,
   and most boundaries are token-aligned.
4. The packed scorer agrees with the plain one too.

Run it again on the pod with the 32B model before scoring anything:
  python scripts/sanity_checks.py --model Qwen/Qwen3-32B --tol 0.2
"""

import argparse
import sys

from logit_monitor import SENTENCES
from logit_monitor.backends import HFBackend
from logit_monitor.boundaries import find_boundaries
from logit_monitor.checks import actual_vs_random, manual_sum_max_diff
from logit_monitor.forcing import build_forced_input, build_prompt
from logit_monitor.scoring import score_cot

PROMPTS = [
    "Why is the sky blue?",
    "How do I reverse a list in Python?",
    "Give me a simple recipe for pancakes.",
    "What causes the seasons on Earth?",
    "Summarise the plot of Romeo and Juliet in two sentences.",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--n-prompts", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--min-win-rate", type=float, default=0.9)
    p.add_argument("--min-aligned", type=float, default=0.8)
    p.add_argument("--tol", type=float, default=1e-3,
                   help="allowed gap in checks 2 and 3; raise it for bf16 on GPU")
    args = p.parse_args()

    backend = HFBackend(args.model)
    pairs, forced, gaps, aligned, packed_gaps = [], [], [], [], []
    for user in PROMPTS[: args.n_prompts]:
        prompt_text = build_prompt(backend.tokenizer, user)
        cot, _ = backend.generate(prompt_text, max_new_tokens=args.max_new_tokens, temperature=0)
        pairs += actual_vs_random(backend, prompt_text, cot)
        bounds = find_boundaries(cot, 12)
        for b in bounds[:4]:
            forced.append(build_forced_input(
                backend.tokenizer, prompt_text + cot[: b.pos], b.lead + SENTENCES[0]))
        cached = score_cot(backend, prompt_text, cot, bounds, SENTENCES, scorer="cached")
        plain = score_cot(backend, prompt_text, cot, bounds, SENTENCES, scorer="plain")
        packed = score_cot(backend, prompt_text, cot, bounds, SENTENCES, scorer="packed")
        for c, k, q in zip(cached, packed, plain):
            aligned.append(c["aligned"])
            if c["aligned"]:
                gaps.append(abs(sum(c["token_logprobs"]) - sum(q["token_logprobs"])))
                packed_gaps.append(abs(sum(k["token_logprobs"]) - sum(q["token_logprobs"])))

    wins = sum(actual > rand for actual, rand in pairs)
    rate = wins / len(pairs) if pairs else 0.0
    ok1 = bool(pairs) and rate >= args.min_win_rate
    print(f"check 1: actual sentence beat the random one at {wins}/{len(pairs)} "
          f"boundaries ({rate:.0%}) -> {'PASS' if ok1 else 'FAIL'}")

    gap = manual_sum_max_diff(backend, forced)
    ok2 = gap <= args.tol
    print(f"check 2: largest gap between batched and manual score over "
          f"{len(forced)} inputs = {gap:.2e} -> {'PASS' if ok2 else 'FAIL'}")

    share = sum(aligned) / len(aligned)
    worst = max(gaps) if gaps else float("inf")
    ok3 = worst <= args.tol and share >= args.min_aligned
    print(f"check 3: cached vs plain scorer, largest gap {worst:.2e} over {len(gaps)} scores; "
          f"{share:.0%} of boundaries token-aligned -> {'PASS' if ok3 else 'FAIL'}")
    worst_packed = max(packed_gaps) if packed_gaps else float("inf")
    ok4 = worst_packed <= args.tol
    print(f"check 4: packed vs plain scorer, largest gap {worst_packed:.2e} over "
          f"{len(packed_gaps)} scores -> {'PASS' if ok4 else 'FAIL'}")
    sys.exit(0 if ok1 and ok2 and ok3 and ok4 else 1)


if __name__ == "__main__":
    main()
