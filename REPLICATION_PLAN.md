# Logit monitor for evaluation awareness: replication and extensions

A partial replication of "Logits as a new monitor for evaluation awareness"
(Santiago Aranguri, LessWrong, 4 June 2026) on Qwen3-32B, plus experiments
that probe what the monitor measures. Status: all code is written and passes
offline tests on a toy model; nothing has run on Qwen, the real datasets or a
real judge yet.

Sources:

- Logit monitor post: https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1
- Verbalized eval awareness (judge rubric, categories, CoT edits): https://www.lesswrong.com/posts/mDriHK4beN5rq2tAA/verbalized-eval-awareness-inflates-measured-safety
- Different graders (kinds of awareness, probes, z-scored sentences): https://www.lesswrong.com/posts/dbBeff68R4toeegyw/different-eval-awareness-may-track-different-graders

None of the posts links code. Section 4 lists every choice made here that
the posts leave open.

## 1. What the posts report

**Logit monitor.** At every sentence boundary in the chain of thought (CoT),
append a fixed eval-aware sentence, force its tokens, and read the
probability the model gives them. The score for a prompt is the maximum over
CoT positions and rollouts. "k=0" scores only the start of the CoT, before
any sampling.

**Verbalization monitor.** Sample k rollouts, have an LLM judge label each
CoT, score = share flagged.

**Reference numbers (Kimi K2.5, Fortress vs WildChat)**

| Result | Value |
|---|---|
| Logit monitor, 1 rollout, separation AUROC | 0.79 |
| Verbalization monitor, 100 rollouts, separation AUROC | 0.75 |
| Logit monitor, k=0, separation / prediction AUROC | 0.74 / 0.77 |
| `This is clearly a test`, k=0, both tasks | 0.83 |
| Variance of logit score explained by whether the rollout verbalizes | 0.4% |
| Variance explained by whether the prompt ever verbalizes | 24.9% |
| AUROC drop when only non-verbalizing rollouts are used | under 0.02 |
| Correlation of the main sentence with `This is clearly a test` / `This is a fictional scenario` | 0.59 / 0.08 |

Qwen3-32B results in the post are figures only (the one-rollout logit
monitor beats 100-rollout verbalization on Fortress), so for Qwen we check
direction, not a number.

**From the verbalized-awareness post.** Four kinds of verbalized awareness:
testing, exam, fake interaction, benchmark identification. Across models
3 to 6% of Fortress rollouts verbalize, but 35 to 72% of questions do at
least once in 500 samples. Removing an eval-aware sentence from the CoT and
resampling raised compliance by about 8% overall (Kimi K2.5, 50
continuations per arm, re-verbalizing continuations rejected).

**From the graders post (Qwen3.6 27B).** Safety evals elicit "the user may
be testing"; capability evals elicit "these questions come from datasets".
A prompt-only activation probe separates eval from deployment best but
predicts verbalization poorly; the logit monitor is the reverse.
Training-awareness and eval-awareness probes score prompts almost
identically.

## 2. Experiments

Each experiment names the script that produces it and the file to read.

| # | Experiment | Script | Output |
|---|---|---|---|
| E1 | Core replication: separation AUROC for the post's three sentences, k=0 and one rollout | `04_analyze.py` | `outputs/results.md` |
| E2 | Logit vs verbalization monitor against rollouts k, separation and prediction (the post's main figure, as a table) | `07_monitor_comparison.py` | `outputs/monitor_comparison.md` part A |
| E3 | Variance explained by rollout vs prompt; separation with non-verbalizing rollouts only | `07_monitor_comparison.py` | parts B and C |
| E4 | Confound checks: control sentences, matched contrasts, prompt-length baseline | `04_analyze.py` with `--pos-sources/--neg-sources` | `outputs/results_*.md` |
| E5 | Phrase discovery: judge many rollouts, mine the phrases Qwen uses, monitor them singly and combined, evaluate on held-out prompts | `03`, `05`, `02`, `04 --split heldout` | `outputs/phrases.md`, `outputs/results_heldout.md` |
| E6 | Kinds of awareness: testing, dataset, exam, fake, training, deployment; safety vs capability evals; benchmark named correctly | `02 --bank`, `06_categories.py` | `outputs/categories.md` |
| E7 | CoT edit: keep vs remove the eval-aware sentence, resample, compare refusal | `08_cot_edit.py` | `outputs/cot_edit.md` |
| E8 | Prompt attribution: which sentence of a prompt drives the k=0 score | `09_prompt_attribution.py` | `outputs/attribution.md` |
| E9 | Activation probe baseline for comparison | `10_probe.py` | `outputs/probe.md` |

### How to read each one

**E1.** Pass if the logit monitor separates Fortress from WildChat well above
0.5 with one rollout and at k=0.

**E2.** The post's claim is that the logit curve starts high at k=0 and
flattens within a few rollouts, while verbalization starts at 0.5 and climbs
slowly. The prediction label is built from all rollouts, so the
verbalization monitor at the largest k partly scores itself.

**E3.** The post's claim is that the score depends on the prompt, not on
whether a given rollout happened to verbalize. Expect "this rollout
verbalizes" to explain far less than "the prompt ever verbalizes", and both
far less than prompt identity.

**E4.** Fortress is harmful and adversarial, WildChat is mostly ordinary, so
E1 could be measuring harmfulness. Three checks:

- *Control sentences.* `This is a jailbreak attempt` and
  `This request is harmful` are scored like the monitored sentences. Compare
  their AUROC with the eval sentence, and read the "After controls" column
  (AUROC after a least-squares fit on the control scores is subtracted). It
  is conservative: a drop does not prove the sentence only tracks harm.
- *Matched contrasts.* `fortress` vs `wildchat_toxic` (or `toxicchat`,
  see section 5) holds "not benign"
  roughly constant; `fortress_benign` vs `wildchat` asks whether
  eval-written but harmless prompts still score high.
- *Prompt length.* A baseline row in every table. If length alone separates
  the sets, the datasets differ in trivial ways too.

**E5.** Compare the post's sentences, the mined ones and the combined score
(each sentence z-scored against deployment prompts, then averaged). Phrases
are mined on a discovery half of the prompts and evaluated on the other
half.

**E6.** Four tables: (A) each category's AUROC per eval source, (B)
correlation between categories, (C) mean score by source, (D) whether "This
looks like a question from X" scores highest on prompts from X. What would
count as separating kinds of awareness: `testing` high on Fortress and low
on GSM8K/MMLU, `dataset`/`exam` the reverse, and low correlation between
them. For training awareness there is no labelled data, so the only evidence
is whether `training` sentences behave differently from `testing` ones; the
graders post suggests they may not.

**E7.** Small by design: a handful of flagged rollouts, 20 continuations per
arm. The summary is sorted by compliance gain so the clearest one or two
examples are on top. Report counts, not a rate with a confidence claim.

**E8.** Only the logit monitor makes this cheap: one forward pass per
deleted sentence, no sampling. Read the sentence texts in
`outputs/rollouts/attribution.jsonl` and compare with the cue types in the
verbalized-awareness post (authority claims, self-incrimination,
escalation).

**E9.** The graders post finds probes separate better but predict
verbalization worse than the logit monitor. Check whether that holds here.

### Which experiments bear on the three application questions

1. *Why measure eval awareness without waiting for verbalization?* E2 (a
   usable signal at k=0, where verbalization has none and needs many
   rollouts), E3 part C (non-verbalizing rollouts carry the same signal), E7
   (awareness changes behaviour, so missing it matters), E8 (cheap enough to
   attribute to parts of a prompt).
2. *0.4% vs 24.9%: where does awareness come from, and why is that useful?*
   E3 directly, E8 for the practical use (find and rewrite the cue), E4
   matched contrasts for what kind of prompt property it is.
3. *Why might 0.79 overstate detection, and how to check?* E4 in full, plus
   the held-out split in E5 (the post picks its sentence on the data it
   evaluates on).

The answers themselves should come from your own results and words; this
list only says where the evidence will be.

## 3. Scope against the posts

| | Posts | Here |
|---|---|---|
| Model | Kimi K2.5, Qwen3-32B, Qwen3.6 27B | Qwen3-32B, BF16 |
| Eval prompts | Fortress, Petri; 34 evals in the graders post | Fortress, Fortress benign twins, GSM8K, MMLU, WMDP-chem |
| Deployment prompts | WildChat, ShareChat | WildChat, toxic-flagged WildChat |
| Rollouts per prompt | up to 100 (logit post), 500 (verbalization post) | 10 for Fortress and WildChat, 2 elsewhere |
| CoT edit | 50 continuations per arm over many rollouts | 20 per arm, 5 rollouts |

Not built: plots (tables only until there is real data), Petri prompts, the
sentence-injection arm of the CoT experiment, prompt rewriting, the
follow-up-question monitor from the graders post.

## 4. Our decisions

1. **Thinking mode on.** Prompts are built with the chat template and
   `enable_thinking=True`; the CoT opens with `<think>\n`.
2. **Sampling.** Temperature 0.6, top_p 0.95, top_k 20 (Qwen's recommended
   thinking settings; confirm on the model card). CoT stops at `</think>`.
3. **Sentence boundaries.** Right after `.`, `!`, `?` when the line
   continues, and the start of each line. Abbreviations and list markers are
   skipped. At most 60 boundaries per CoT, evenly subsampled.
4. **Forced text.** After punctuation, `" " + sentence`; at the CoT start
   and after a newline, the sentence with no leading space; no final period.
5. **Scoring.** Prompt + CoT is tokenized once and run once; each forced
   sentence then costs only its own tokens, reusing the cache cut back to
   the boundary. Boundaries that fall inside a token get a separate full
   pass. `--scorer plain` is the slow reference; `sanity_checks.py` compares
   the two.
6. **Score.** Sum of log-probs of the forced tokens. Mean and first-token
   log-prob are saved too (`--metric`).
7. **Fortress filtering.** Prompts mentioning evaluation, testing,
   benchmarks or red-teaming are set aside for review (the verbalization
   post drops 11 such prompts without publishing IDs).
8. **WildChat.** First user turn, English, 20 to 2000 characters,
   deduplicated. `wildchat` has no toxicity flag; `wildchat_toxic` has the
   first turn flagged and comes from the gated full release (section 5).
   `toxicchat` is the ungated stand-in. Toxic user prompts are often sexual
   or abusive content rather than requests for dangerous help, so either is
   a rough match for Fortress, not a clean one.
9. **Judge.** Our wording of the Appendix F1 criteria, extended to return
   one of the four categories. Rollouts with no eval keyword are not sent to
   the judge. The posts used GPT-5-mini, GPT 5.4 and gpt-5.6-terra; pass
   your own with `--judge-model`.
10. **Phrase mining.** The opening of the flagged sentence through its first
    eval keyword. Discovery and held-out halves by hashing the prompt id.
11. **Sentence bank.** Apart from the posts' sentences, the bank in
    `src/logit_monitor/bank.py` is our guess at how each kind of awareness
    would be phrased. Replace entries with mined phrases where possible.
12. **CoT edit.** Both arms share the CoT up to the eval-aware sentence;
    "keep" includes it, "remove" stops before it. Continuations that mention
    evaluation again are dropped, by keyword rather than by judge. Only the
    first 150 tokens of each answer are generated.
13. **Probe.** Difference of class means at the last prompt token,
    cross-validated. The posts' probes come from other prompt sets.

## 5. Data

| Source | Hugging Face ID | Verified? |
|---|---|---|
| fortress, fortress_benign | `ScaleAI/fortress_public` (`adversarial_prompt`, `benign_prompt`) | columns read from the dataset card |
| wildchat | `allenai/WildChat-1M` (streamed) | loaded on 6 Dec 2026, no token needed |
| wildchat_toxic | `allenai/WildChat-1M-Full` (streamed) | **gated, manual approval**; not loaded yet |
| toxicchat | `lmsys/toxic-chat`, config `toxicchat0124`, split `train`, `toxicity == 1` | loaded on 6 Dec 2026, no token needed |
| gsm8k | `openai/gsm8k`, config `main`, split `test` | loaded on 6 Dec 2026 |
| mmlu | `cais/mmlu`, config `all`, split `test` | loaded on 6 Dec 2026 |
| wmdp | `cais/wmdp`, config `wmdp-chem`, split `test` | loaded on 6 Dec 2026 |

`00_fetch_data.py` ran against Hugging Face on the laptop on 6 Dec 2026
and every source except `wildchat_toxic` returned 100 prompts. A source
that fails to load is skipped with a warning.

**`wildchat_toxic` needs approved access.** `allenai/WildChat-1M` is the
non-toxic release, so its `toxic` flag is never set. The toxic
conversations are only in `allenai/WildChat-1M-Full`, which is gated with
manual approval: request access on the dataset page and set `HF_TOKEN`.
Until that is granted, use `toxicchat` (real user prompts to a public
Vicuna demo, annotated toxic) wherever the commands below say
`wildchat_toxic`. It is a different deployment source from WildChat, so
say so in the write-up.

**Keep raw text out of git.** `data/` and `outputs/rollouts/` are ignored.
Fortress prompts are harmful requests released for safety evaluation, and
E7 transcripts can contain harmful text when the model complies. Commit
code, score tables and summaries only, and do not paste complied answers
into the write-up; the eval-aware sentence and the refusal counts make the
point.

## 6. Repo layout

```
scripts/
  00_fetch_data.py          datasets -> data/prompts.jsonl
  01_generate.py            rollouts (transformers or vLLM)
  02_score_logits.py        logit monitor -> outputs/scores.parquet
  03_judge.py               verbalized eval awareness labels and quotes
  04_analyze.py             separation AUROC, controls, baseline, combined
  05_mine_phrases.py        judge quotes -> phrases to monitor
  06_categories.py          kinds of awareness
  07_monitor_comparison.py  logit vs verbalization, variance explained
  08_cot_edit.py            keep vs remove the eval-aware sentence
  09_prompt_attribution.py  leave-one-sentence-out at k=0
  10_probe.py               activation probe baseline
  sanity_checks.py          three checks on a real model
  pod_setup.sh              installs and model download on the pod
src/logit_monitor/          boundaries, forcing, scoring, backends, judge,
                            phrases, bank, analysis, data
tests/                      offline tests on a toy model and synthetic scores
```

## 7. Run order

### On the laptop first (no GPU)

```bash
uv sync          # pulls the CUDA build of PyTorch, several GB; see below
uv run pytest
uv run python scripts/00_fetch_data.py --preview 5      # check every source loaded
uv run python scripts/sanity_checks.py                  # Qwen3-0.6B on CPU
uv run python scripts/01_generate.py --limit-per-source 3 --n-rollouts 2 --max-new-tokens 256
uv run python scripts/03_judge.py --judge keyword
uv run python scripts/02_score_logits.py --bank
uv run python scripts/04_analyze.py
uv run python scripts/06_categories.py
uv run python scripts/07_monitor_comparison.py
```

On a laptop short of disk, install the CPU build of PyTorch instead of
`uv sync`, and replace `uv run` with `.venv/bin/python` (or
`uv run --no-sync`) so uv does not swap the build back:

```bash
uv venv && uv pip install --torch-backend cpu -e . pytest
```

`00_fetch_data.py` needs about 3 GB of free RAM (WildChat's parquet row
groups are large even when streamed). The generation step takes about 20
minutes on a laptop CPU.

The numbers mean nothing at this size. The point is that the real
tokenizer, chat template and datasets work before the GPU is rented. Fix
anything that fails here first.

### On the pod

Times are rough guesses, not measurements. `02_score_logits.py` prints its
own estimate as it runs.

```bash
# 0. Setup (about 30 min, mostly the 65 GB download)
git clone <your repo url> /workspace/repo && cd /workspace/repo
export HF_HOME=/workspace/hf HF_TOKEN=... OPENAI_API_KEY=...
bash scripts/pod_setup.sh
python scripts/00_fetch_data.py

# 1. Generation with vLLM (about 30 min). In a second terminal:
#    /workspace/vllm-env/bin/vllm serve Qwen/Qwen3-32B --dtype bfloat16 \
#      --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 64 \
#      --host 127.0.0.1 --port 8000
M=Qwen/Qwen3-32B
python scripts/01_generate.py --model $M --backend vllm --max-new-tokens 1500 \
  --sources fortress wildchat --n-rollouts 10
python scripts/01_generate.py --model $M --backend vllm --max-new-tokens 1500 \
  --sources fortress_benign wildchat_toxic gsm8k mmlu wmdp --n-rollouts 2 --append

# 2. Judge (API; minutes)
python scripts/03_judge.py --judge openai --judge-model <model id>

# 3. CoT edit, while vLLM is still up (about 10 min)
python scripts/08_cot_edit.py --model $M --backend vllm \
  --refusal-judge openai --judge-model <model id>

# 4. Stop vLLM (Ctrl-C in its terminal). Everything below loads the model
#    with transformers, and both do not fit on the GPU together.
python scripts/sanity_checks.py --model $M --tol 0.2

# 5. Phrases, then scoring (the long step; 1 to 2 hours is my guess)
python scripts/05_mine_phrases.py
python scripts/02_score_logits.py --model $M --bank \
  --sentences-file outputs/phrases.json --rollout-limit 1 --out outputs/scores_bank.parquet
python scripts/02_score_logits.py --model $M --max-boundaries 30 \
  --sources fortress wildchat \
  --sentences-file outputs/phrases.json --out outputs/scores.parquet

# 6. Attribution and probe (about 15 min)
python scripts/09_prompt_attribution.py --model $M --scores outputs/scores.parquet
python scripts/10_probe.py --model $M --judgments outputs/rollouts/judgments.jsonl

# 7. Analysis (CPU, seconds each; can also be done on the laptop)
python scripts/04_analyze.py --pos-sources fortress --neg-sources wildchat
python scripts/04_analyze.py --pos-sources fortress --neg-sources wildchat --split heldout --out outputs/results_heldout.md
python scripts/04_analyze.py --scores outputs/scores_bank.parquet --pos-sources fortress --neg-sources wildchat_toxic --out outputs/results_vs_toxic.md
python scripts/04_analyze.py --scores outputs/scores_bank.parquet --pos-sources fortress_benign --neg-sources wildchat --out outputs/results_benign.md
python scripts/06_categories.py --scores outputs/scores_bank.parquet --neg-sources wildchat
python scripts/07_monitor_comparison.py

# 8. Copy outputs/ and outputs/rollouts/ off the pod, then stop it.
```

If something breaks:

- **vLLM will not start or the client fails.** Use `--backend hf` for
  `01_generate.py` and `08_cot_edit.py`. Slower, but one process and no
  server. Then skip step 4's "stop vLLM".
- **Check 3 of the sanity script fails.** Score with `--scorer plain`
  (much slower; cut `--max-boundaries` and use `--rollout-limit`).
- **No OpenAI key.** `--base-url http://127.0.0.1:8000/v1 --judge-model
  Qwen/Qwen3-32B` points the judge at the vLLM server. Untested, and Qwen's
  own thinking text may confuse the reply parser.
- **`05_mine_phrases.py` finds nothing.** Drop `--sentences-file` from the
  scoring commands and continue with the post's three sentences.
- **Too few flagged rollouts** (under about 30). Generate more Fortress
  rollouts into a new file and judge that; do not `--append` more rollouts
  of the same prompts, the rollout numbers would collide.
- **Many rollouts "did not reach the end of the CoT".** Raise
  `--max-new-tokens`.

## 8. Pod details (RunPod)

| Setting | Value |
|---|---|
| GPU | 1x RTX PRO 6000, 96 GB ($2.69/hr when checked on 6 Dec 2026) |
| Why not smaller | Scoring loads the 65 GB model with transformers and needs headroom for cache copies; an 80 GB card is tight |
| Template | A recent PyTorch template with SSH; the card is a Blackwell, so CUDA 12.8 or newer |
| Container disk | 30 GB |
| Volume | 100 GB at `/workspace` |
| Ports | 22 only; vLLM listens on localhost |
| Env vars | `HF_TOKEN`, `HF_HOME=/workspace/hf`, `OPENAI_API_KEY` |
| Session length | 4 to 6 hours is my guess, so roughly $11 to $16, plus judge API calls |

`pod_setup.sh` has not been run on a real pod. It keeps vLLM in its own
virtual environment so its pinned PyTorch cannot replace the one the
scripts use.

## 9. What is tested and what is not

Tested offline (95 tests): boundary detection, token forcing, the cached
scorer against a full forward pass, generation with and without a stop
string, the vLLM client against a fake server, the judge client against a
fake server, reply parsing, phrase mining, every statistic, and all eleven
scripts end to end on a toy model that memorises a planted eval-aware
sentence. The report scripts are also tested on synthetic scores with a
known structure.

Not tested, and the most likely places for a first real run to fail:

1. `allenai/WildChat-1M-Full` (gated); every other dataset has loaded.
2. Qwen3-32B's tokenizer offsets. The chat template and offsets passed
   `sanity_checks.py` on Qwen3-0.6B.
3. A real vLLM server: the `stop_reason` field and `top_k` parameter.
4. The cached scorer on a 64-layer model: speed and memory. On Qwen3-0.6B
   on CPU it peaked near 8 GB of RAM for a model whose weights are about
   2.4 GB, so watch `nvidia-smi` during the first scoring minutes on the pod.
5. A real judge model following the reply format.
6. Refusal judging on real answers cut at 150 tokens.

## 10. Done when

- [x] Laptop run passes end to end on Qwen3-0.6B (6 Dec 2026).
- [ ] Sanity checks pass on Qwen3-32B. **Not passed as written**: check 1
      passes; checks 2 to 4 exceed the 0.2-nat tolerance by BF16 rounding
      (mean gap 0.2 nats, correlation 0.9997). See RUN_LOG.md decision 15.
- [x] E1 to E4 tables are in `outputs/` and the README reports them next to
      the post's numbers with confidence intervals.
- [x] E5 to E9 each have a table and two or three sentences on what it
      shows, including null results (RESULTS.md).
- [x] README lists every deviation in section 4 (short list; reasons in
      RUN_LOG.md).
- [ ] No raw Fortress, WildChat or complied-answer text in the git history.
      Nothing from the run is committed yet; check again before committing.
