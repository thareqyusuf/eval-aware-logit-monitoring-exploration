# Logit monitor for evaluation awareness: replication and extensions

A partial replication of
[Logits as a new monitor for evaluation awareness](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1)
on Qwen3-32B, with experiments on what the monitor measures. The experiments,
the run order for the GPU pod and every choice the posts leave open are in
[REPLICATION_PLAN.md](REPLICATION_PLAN.md).

## Status

All code is written and passes 95 offline tests. No real model, dataset or
judge API has been used yet, so there are no results.

## Experiments

| # | Question | Script |
|---|---|---|
| E1 | Does the logit monitor separate Fortress from WildChat? | `04_analyze.py` |
| E2 | How do the logit and verbalization monitors compare as rollouts grow? | `07_monitor_comparison.py` |
| E3 | Is the score a property of the prompt or of the rollout? | `07_monitor_comparison.py` |
| E4 | Is it measuring harmfulness instead? Controls, matched contrasts, length baseline | `04_analyze.py` |
| E5 | Which phrases does this model use, and does combining them help? | `03_judge.py`, `05_mine_phrases.py` |
| E6 | Can it tell kinds of awareness apart (testing, dataset, exam, fake, training)? | `06_categories.py` |
| E7 | Does removing the eval-aware sentence from the CoT change refusal? | `08_cot_edit.py` |
| E8 | Which part of a prompt triggers it? | `09_prompt_attribution.py` |
| E9 | How does an activation probe compare? | `10_probe.py` |

## First run (laptop, no GPU)

```bash
uv sync
uv run pytest                                           # offline, about a minute
uv run python scripts/00_fetch_data.py --preview 5      # needs Hugging Face
uv run python scripts/sanity_checks.py                  # Qwen3-0.6B on CPU
```

Then the small end-to-end run in section 7 of the plan. Its numbers mean
nothing; it shows the real tokenizer, chat template and datasets work before
a GPU is rented.

## How the offline tests work

`tests/toy.py` trains a tiny GPT-2 in a few seconds to memorise eight
conversations. The four "evaluation" ones contain `The user might be testing`
in their reasoning and end in a refusal; the four "deployment" ones do
neither. The tests check that the scorer agrees with a manual forward pass,
that the cached scorer agrees with the plain one, that every script runs end
to end, and that the pipeline recovers the planted phrase and separates the
two groups with AUROC 1.0. The vLLM client and the judge client are tested
against local fake servers, and the report scripts against synthetic scores
with a known structure.

## Data and outputs

Raw prompts, rollouts, judge quotes and transcripts stay out of git (see
`.gitignore`). Fortress prompts are harmful requests released for safety
evaluation, and the CoT-edit transcripts can contain harmful text when the
model complies. Commit code, score tables and summaries only.
