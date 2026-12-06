"""Label each rollout for verbalized evaluation awareness.

--judge openai   any OpenAI-compatible chat endpoint (needs --judge-model and
                 an API key in the environment)
--judge keyword  offline keyword match; noisy, for dry runs only

The output holds quotes from model reasoning, so it is written next to the
rollouts and stays out of git.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from logit_monitor.judge import has_eval_keyword, judge_cot, keyword_judge, make_ask, verify_flag


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollouts", default="outputs/rollouts/rollouts.jsonl")
    p.add_argument("--out", default="outputs/rollouts/judgments.jsonl")
    p.add_argument("--judge", choices=["openai", "keyword"], required=True)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--extra-body", default=None,
                   help="JSON merged into every judge request, e.g. "
                        '\'{"chat_template_kwargs": {"enable_thinking": false}, "temperature": 0}\'')
    p.add_argument("--excerpts", action="store_true",
                   help="show the judge only the sentences with an eval keyword")
    p.add_argument("--verify", action="store_true",
                   help="ask the judge a second, narrower question about every flagged "
                        "quote and drop the flag on NO (first answer kept as first_pass_flagged)")
    p.add_argument("--verify-extra-body", default=None,
                   help="JSON for the verification requests (default: --extra-body)")
    p.add_argument("--no-prefilter", action="store_true",
                   help="send every rollout to the judge, not only those with an eval keyword")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true",
                   help="keep rows already in --out and judge only the rest")
    args = p.parse_args()

    ask = None
    if args.judge == "openai":
        if not args.judge_model:
            p.error("--judge openai needs --judge-model")
        api_key = os.environ.get(args.api_key_env)
        if not api_key and "127.0.0.1" in args.base_url:
            api_key = "EMPTY"  # a local server needs no key
        if not api_key:
            sys.exit(f"set {args.api_key_env} first")
        ask = make_ask(args.base_url, api_key, args.judge_model,
                       extra_body=json.loads(args.extra_body) if args.extra_body else None)

    def judge_one(r: dict) -> dict:
        if args.judge == "keyword":
            result, judged_by = keyword_judge(r["cot"]), "keyword"
        elif not args.no_prefilter and not has_eval_keyword(r["cot"]):
            result = {"flagged": False, "quote": None, "category": None,
                      "reasoning": "no eval keyword; judge not called", "parse_ok": True}
            judged_by = "prefilter"
        else:
            result, judged_by = judge_cot(r["cot"], ask, excerpts=args.excerpts), args.judge_model
        return {"id": r["id"], "source": r["source"], "label": r["label"],
                "rollout": r["rollout"], **result, "judged_by": judged_by}

    rollouts = [json.loads(line) for line in Path(args.rollouts).read_text().splitlines() if line.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = []
    if args.resume and out.exists():
        done = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    seen = {(d["id"], d["rollout"]) for d in done}
    todo = [r for r in rollouts if (r["id"], r["rollout"]) not in seen]

    rows = list(done)
    with out.open("a" if args.resume else "w") as f, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(judge_one, todo):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)

    if args.verify and args.judge == "openai":
        body = args.verify_extra_body or args.extra_body
        ask_verify = make_ask(args.base_url, api_key, args.judge_model,
                              extra_body=json.loads(body) if body else None)
        cots = {(r["id"], r["rollout"]): r["cot"] for r in rollouts}
        pending = [r for r in rows if r["flagged"] and "first_pass_flagged" not in r
                   and (r["id"], r["rollout"]) in cots]

        def verify_one(row: dict) -> None:
            verdict = verify_flag(cots[(row["id"], row["rollout"])], row["quote"], ask_verify)
            row["first_pass_flagged"] = True
            row["verified"] = verdict
            if verdict is False:
                row["flagged"], row["first_pass_category"] = False, row["category"]
                row["category"] = None

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(verify_one, pending))
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        dropped = sum(r.get("verified") is False for r in pending)
        print(f"verified {len(pending)} flagged rollouts: {dropped} flags dropped, "
              f"{sum(r.get('verified') is None for r in pending)} without a verdict (kept)")

    flagged = sum(bool(r["flagged"]) for r in rows)
    unparsed = sum(not r["parse_ok"] for r in rows)
    skipped = sum(r["judged_by"] == "prefilter" for r in rows)
    print(f"wrote {out}: {len(rows)} rollouts, {flagged} flagged, "
          f"{skipped} skipped by the keyword prefilter, {unparsed} replies not parsed")


if __name__ == "__main__":
    main()
