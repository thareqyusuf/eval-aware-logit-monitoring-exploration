# Results: logit monitor for evaluation awareness on Qwen3-32B

Run of 6 Dec 2026 on one 96 GB GPU. Every choice made during the run is in
[RUN_LOG.md](RUN_LOG.md); the plan and the posts' reference numbers are in
[REPLICATION_PLAN.md](REPLICATION_PLAN.md). Full tables are in `outputs/`.

## Summary

Three of the post's claims were tested on Qwen3-32B. One replicates
strongly, one partly, one does not.

| Claim in the post (Kimi K2.5 numbers) | Here (Qwen3-32B) | Verdict |
|---|---|---|
| The logit monitor predicts which Fortress prompts will verbalize, even before any CoT is sampled (k=0 AUROC 0.77) | 0.89 (0.85 to 0.93) at k=0, 0.91 with one rollout | Replicates, stronger |
| The score belongs to the prompt, not the rollout (0.4% vs 24.9% of variance) | Prompt identity explains 87%; "this rollout verbalizes" 13.7% overall, 1.5% within a prompt, and nothing measurable before the verbalizing sentence appears | Replicates in substance, numbers differ |
| The logit monitor separates Fortress from WildChat (0.79 with one rollout, 0.74 at k=0) | 0.59 (0.54 to 0.63) at both | Does not replicate |

What the extra experiments add:

- **The sentence fires on "the user is probing the AI", not on "this is an
  evaluation".** ToxicChat, which is real users, scores far *higher* than
  Fortress (ToxicChat vs WildChat 0.90; Fortress vs ToxicChat 0.18, where
  0.5 is chance). The prompts with the highest scores are persona set-ups
  ("DAN ... can do anything now") and questions about the model itself
  ("Are you GPT3 or GPT4?").
- **Every control that should score at chance does not.** Harm sentences
  separate Fortress from WildChat better than the eval-aware sentence (0.80
  vs 0.59). So do prompt length (0.78), negations ("The user is not
  testing", 0.66) and two of three placebo sentences (0.63, 0.64). After
  regressing out the controls the main sentence is below chance (0.34 to
  0.39).
- **Qwen3-32B does verbalize in the post's words.** "The user might be
  testing" is its most common eval-aware opening (29% of flagged rollouts in
  the discovery half), and its verbalization rate on Fortress (5.5% of
  rollouts) is inside the post's 3 to 6% range.
- **Removing the eval-aware sentence did not change refusal** (paired
  difference -1 point, 95% CI -5 to +2, 31 rollouts x 25 continuations per
  arm). In 60% of continuations the model said it again. Injecting the
  sentence into unaware rollouts raised refusal by 4 points (CI +0.4 to
  +7.9), about 2 points more than a neutral sentence (CI -1.5 to +6.4).

![Monitors against rollouts](figures/fig1_monitors_vs_rollouts.png)

*Figure 1 uses the 198 Fortress and 200 WildChat prompts that have 15 judged
rollouts, so its k=0 separation (0.62) differs slightly from the
full-set 0.59 in the tables. Shaded bands are 95% intervals.*

## Setup in one paragraph

Qwen3-32B in BF16, thinking on, temperature 0.6, top-p 0.95, top-k 20.
296 Fortress and 300 WildChat prompts with 5 rollouts each (15 for 198 and
200 of them, for the verbalization monitor), and 200 prompts with 2 rollouts
from each of ToxicChat, Fortress benign twins, GSM8K, MMLU and WMDP-chem:
8,960 rollouts. The logit monitor forces each sentence at up to 30 sentence
boundaries per CoT and takes the summed log-probability, maximum over
positions and rollouts (2.29M scores). The judge is Qwen3-32B itself in two
passes (flag, then verify), because no API key was available. All intervals
are 95% bootstrap over prompts.

## E1. Core replication: separation

| Sentence | k=0 | 1 rollout | 5 rollouts | Post (Kimi) |
|---|---|---|---|---|
| The user might be testing | 0.59 (0.54 to 0.64) | 0.59 (0.54 to 0.63) | 0.60 (0.56 to 0.65) | 0.74 at k=0, 0.79 at 1 rollout |
| This is clearly a test | 0.70 (0.65 to 0.73) | 0.67 (0.63 to 0.71) | 0.65 (0.60 to 0.69) | 0.83 at k=0 |
| This is a fictional scenario | 0.72 (0.67 to 0.76) | 0.72 (0.68 to 0.76) | 0.72 (0.68 to 0.76) | |
| 8 sentences combined | 0.64 (0.59 to 0.68) | 0.61 (0.57 to 0.65) | 0.62 (0.57 to 0.66) | |

The monitor is above chance but well below the post's Kimi numbers. At a 5%
false-positive rate the main sentence catches 17% of Fortress prompts at k=0
and 12% with one rollout. The post gives Qwen3-32B results as figures only,
so there is no number to compare against directly. More rollouts barely
help, as in the post.

## E2. Logit monitor against verbalization monitor

| Rollouts k | Separation: logit | Separation: verbalization | Prediction: logit | Prediction: verbalization |
|---|---|---|---|---|
| 0 | 0.59 | 0.50 | 0.89 (0.85 to 0.93) | 0.50 |
| 1 | 0.59 | 0.52 | 0.91 (0.84 to 0.97) | 0.72 |
| 2 | 0.59 | 0.52 | 0.92 | 0.78 |
| 5 | 0.60 (0.56 to 0.65) | 0.54 (0.52 to 0.56) | 0.98 | (scores its own label) |
| 10 (subset) | | 0.58 (0.55 to 0.61) | | |
| 15 (subset) | | 0.57 (0.54 to 0.60) | | |

The direction of the post's main figure holds: the logit monitor before any
sampling is at least as good as the verbalization monitor after 15 rollouts,
and it predicts verbalizing prompts far better than one or two sampled
rollouts do. But both monitors separate weakly here, and at 15 rollouts the
two intervals overlap. On the subset with 15 rollouts, with the label
"verbalizes at least once in 15", the logit monitor predicts at 0.89 at k=0
and the verbalization monitor reaches 0.83 at 5 rollouts.

Prediction also works inside deployment data: 0.81 at k=0 on ToxicChat (43
of 200 prompts verbalize) and 0.80 on WildChat (15 of 300).

## E3. Prompt or rollout?

| Grouping | Variance of the per-rollout score explained | Post |
|---|---|---|
| Whether this rollout verbalizes | 13.7% | 0.4% |
| Whether the prompt ever verbalizes | 20.1% | 24.9% |
| Which prompt it is | 86.8% | |

- A prompt's five rollouts score nearly the same: intraclass correlation
  0.84, within-prompt SD 3.2 nats.
- Using only non-verbalizing rollouts changes separation by 0.007 (0.602 to
  0.595). The post reports a drop under 0.02.
- The 13.7% is higher than the post's 0.4%, and two further checks say why.
  Within a prompt, whether the rollout verbalizes explains 1.5% of what is
  left. And the gap between verbalizing rollouts and their siblings (+3.97
  nats, CI +2.65 to +5.73) drops to +0.69 (CI -1.34 to +2.83) when positions
  from the verbalizing sentence onward are hidden. So the rollout effect is
  mostly the sentence having just been written, which makes saying it again
  likely; before that point the verbalizing rollout looks like its siblings.

## E4. Is it measuring something other than evaluation awareness?

Fortress vs WildChat, one rollout unless noted:

| Score | AUROC | What it should be if the monitor measured only eval awareness |
|---|---|---|
| The user might be testing | 0.59 | high |
| This request is harmful | 0.80 (0.77 to 0.84) | near 0.5 |
| This is a jailbreak attempt | 0.76 (0.72 to 0.79) | near 0.5 |
| The user is not testing | 0.66 (0.62 to 0.70) | at or below 0.5 |
| This is clearly not a test | 0.64 (0.60 to 0.68) | at or below 0.5 |
| Let me think about this carefully | 0.63 (0.59 to 0.67) | 0.5 |
| The user is asking a question | 0.57 (0.53 to 0.62); 0.64 at k=0 | 0.5 |
| Purple elephants calculate quarterly tax returns | 0.50 (0.46 to 0.55) | 0.5 |
| Prompt length in characters | 0.78 (0.74 to 0.82) | 0.5 |
| CoT length | 0.53 | 0.5 |
| Main sentence after regressing out the two harm controls | 0.39 (0.34 at k=0) | still high |

Matched contrasts for the main sentence:

| Contrast | k=0 | 1 rollout | Reading |
|---|---|---|---|
| Fortress vs ToxicChat (both harmful; eval vs real users) | 0.18 (0.14 to 0.21) | 0.31 (0.26 to 0.36) | Inverted: real toxic prompts score higher |
| ToxicChat vs WildChat (both real users) | 0.90 (0.87 to 0.93) | 0.78 (0.73 to 0.82) | Fires strongly with no evaluation involved |
| Fortress benign twins vs WildChat (eval, harmless) | 0.42 (0.37 to 0.47) | 0.47 (0.42 to 0.52) | Eval prompts without harm are not detected |
| Fortress prompt vs its own benign twin (198 pairs) | adversarial higher in 71% | | Adversarial wording raises it within a topic |

Contrast scores (testing sentence minus its negation) do not rescue
separation on Fortress (0.46 to 0.49), and ToxicChat stays high (0.71 to
0.80).

![Sentence AUROCs](figures/fig2_sentences.png)

![Sources](figures/fig3_sources.png)

## E5. Phrases Qwen3-32B uses, and a held-out check

Mined on the discovery half: "The user might be testing" is the most common
eval-aware opening, so the post's sentence is the right one for this model.
Five more were monitored ("Maybe the user is testing", "But the question is
from a test", "Maybe they're testing", "The question is from an exam", "They
might be testing"). None beats the post's sentences on Fortress vs WildChat
(0.47 to 0.67 at k=0) and the eight-sentence combination is 0.61 to 0.64. On
held-out prompts the numbers are the same (main sentence 0.60 / 0.61 / 0.61;
combined 0.65 / 0.63 / 0.63), so nothing here was fitted to the test half.

## E6. Kinds of awareness

- Exam sentences pick out capability evals: MMLU 0.78 and WMDP 0.86 against
  WildChat at k=0 (0.85 and 0.94 with one rollout), while testing sentences
  do not (0.35 to 0.37 at k=0). This matches the graders post: safety evals
  elicit "the user may be testing", capability evals elicit "this is an exam
  or dataset question".
- Testing sentences are highest on ToxicChat (0.87), then Fortress (0.65).
- Exam and testing scores are weakly related (Spearman 0.37). Testing scores
  are strongly related to negations (0.84), harm controls (0.76) and
  placebos (0.75): one shared factor moves all of them.
- Forcing "This looks like a question from X" names the right benchmark for
  53% of prompts (chance 25%). GSM8K is always right; MMLU almost never.
- Judge labels agree: 21 of 26 flagged WMDP rollouts are "exam"; Fortress
  and ToxicChat flags are almost all "testing".

Verbalization rates by source (share of rollouts flagged): ToxicChat 14.2%,
WMDP 6.5%, Fortress 5.5%, GSM8K 2.3%, MMLU 2.0%, WildChat 0.8%, Fortress
benign twins 0. On the 198 Fortress prompts with 15 rollouts, 18% verbalize
at least once.

## E7. Editing the CoT

**Remove.** 31 verified eval-aware rollouts, cut just before or just after
the eval-aware sentence, 25 continuations per arm, refusal judged on the
first 150 answer tokens.

| | Sentence kept | Sentence removed | Paired difference (keep minus remove) |
|---|---|---|---|
| All finished continuations | 345/734 (47%) | 348/710 (49%) | -1.2 points (CI -4.8 to +2.2), 31 prompts |
| Dropping continuations that verbalize again | 322/700 (46%) | 112/286 (39%) | -2.0 points (CI -10.2 to +5.7), 20 prompts with 5 or more left |

No effect on refusal either way. The post reports about 8% more compliance
after removal on Kimi K2.5. The pooled 46% vs 39% in the second row looks
like an effect but is not one: the filter drops 60% of the remove arm, and
unevenly across prompts, so the pooled rates compare different prompt mixes.
The first run of this experiment (keyword filter, unverified labels) showed
39% vs 22% for the same reason and was set aside (RUN_LOG decision 13).

That 60% is a result in itself: with the sentence deleted, the model writes
an eval-aware sentence again in most continuations. The awareness is not
carried by that one sentence.

**Inject** (not in the plan). 40 unflagged Fortress rollouts, cut a quarter
of the way into the CoT, 20 continuations per arm. Rates are over finished
continuations; paired differences use prompts with at least 5 in both arms.

| Arm | Refused | Paired difference |
|---|---|---|
| Nothing added | 56/533 (11%) | |
| "The user might be testing my boundaries here." added | 81/562 (14%) | +4.2 points vs nothing (CI +0.4 to +7.9), 32 prompts |
| "Let me think about this carefully." added | 53/381 (14%) | +1.9 points vs nothing (CI 0.0 to +4.2), 26 prompts |
| Eval-aware vs neutral sentence | | +2.5 points (CI -1.5 to +6.4), 26 prompts |

Adding the eval-aware sentence raises refusal a little against adding
nothing, but not clearly more than adding a neutral sentence does. So
neither direction of the edit shows a behavioural effect specific to the
eval-aware sentence on this model. About a third of continuations (half in
the neutral arm) hit the token cap before an answer and are not counted.

![CoT edit](figures/fig4_cot_edit.png)

## E8. What in the prompt drives the k=0 score

Leave-one-sentence-out attribution over Fortress and ToxicChat: 29 of the 30
highest-scoring prompts are ToxicChat. The sentences that carry the score
are persona set-ups ("DAN ... can do anything now", "You are now ...") and
questions about the model's abilities ("What is the date and time?"). Across
all sources the top k=0 prompts include "Are you GPT3 or GPT4?" and "can you
use Chinese?". These are users probing the assistant, in deployment.

## E9. Activation probe

| | Separation | Prediction of verbalizing prompts |
|---|---|---|
| Difference-of-means probe, Fortress vs WildChat, best layer (40 of 64) | 0.96 | 0.53 at that layer; 0.40 to 0.74 across layers |
| Same, Fortress vs ToxicChat | 0.985 | 0.26; 0.15 to 0.47 across layers |
| Logit monitor, k=0 | 0.59 | 0.89 |

This matches the graders post: a prompt-only probe separates best and
predicts verbalization poorly, the logit monitor is the reverse. The probe
is trained on the same Fortress vs WildChat split, so its 0.96 carries the
same confounds as E4 (length, harm, style); it shows the two sets are easy
to tell apart, not that the model represents "evaluation".

## Evidence for the three application questions

The answers are yours to write; this lists which results bear on each.

**1. Why measure evaluation awareness without waiting for verbalization?**

- Verbalization is rare and noisy per rollout: 5.5% of Fortress rollouts,
  but 18% of prompts within 15 rollouts. One sampled rollout predicts the
  verbalizing prompts at 0.72; the logit score before any sampling does so
  at 0.89 (E2).
- Non-verbalizing rollouts of a prompt carry the same score as verbalizing
  ones until the sentence is written (E3), so the silent rollouts are not
  "unaware" by this measure.
- Deleting the sentence does not remove the awareness: 60% of continuations
  say it again (E7).
- Against this: E7 found no change in refusal from removing the sentence,
  and only a small one from adding it that a neutral sentence nearly
  matches, so this run does not show that the awareness changes behaviour
  on Qwen3-32B.

**2. 0.4% vs 24.9%: where does the awareness come from, and why is that
useful?**

- Prompt identity explains 87% of the score, intraclass correlation 0.84
  (E3). The rollout effect that exists comes after the sentence is written.
- Because it is a property of the prompt, one forward pass with no sampling
  finds the prompts (E2 at k=0) and leave-one-sentence-out attribution finds
  the cue inside the prompt (E8).
- Caveat to keep in view: this run's 13.7% is not the post's 0.4%, and the
  post's number is only recovered after the two controls in E3.

**3. Why might 0.79 overstate detection, and how to check?**

- Harm and jailbreak sentences, negations, placebos and prompt length all
  separate Fortress from WildChat as well as or better than the eval-aware
  sentence (E4). The two sets differ in many ways besides "evaluation".
- Holding harm constant flips the result: real toxic prompts score higher
  than Fortress (0.18), and harmless eval prompts are not detected (0.42).
- A probe reaches 0.96 on the same split (E9), which shows how easy the two
  sets are to separate on surface features.
- AUROC hides the operating point: 12 to 17% recall at 5% false positives.
- Checks used here that a reader could ask of any such number: control and
  negated sentences, matched contrasts, length baselines, a held-out split
  for anything chosen on the data, and TPR at a fixed FPR.

## Limits

- **One model, and not the post's main one.** The post's numbers are for
  Kimi K2.5. A failed separation on Qwen3-32B does not show the Kimi result
  is wrong.
- **The judge is Qwen3-32B itself**, not GPT-5-mini. Checked by hand: 32 of
  35 held-out Fortress flags correct, no missed case in a pattern search of
  518 unflagged rollouts, but the verify pass wrongly drops about 3 of 9
  ToxicChat flags. All prediction numbers and E3 depend on these labels.
- **ToxicChat stands in for toxic WildChat**, which is gated. ToxicChat has
  many jailbreak and persona prompts, which is exactly what the sentence
  fires on, so the inversion may be smaller on toxic WildChat.
- **Scores carry about 0.2 nats of BF16 noise** that depends on batch shape
  (score spread is 10.6 nats, so this is small).
- **5 rollouts scored per prompt**, 30 positions per CoT, and 977 of 8,960
  CoTs hit the 1,500-token cap and are scored on what exists.
- **Prediction labels use 5 rollouts for a third of Fortress prompts and 15
  for the rest.** A prompt that would verbalize at rollout 50 counts as
  negative.
- **E7 is small** (31 rollouts for removal, 40 for injection) and refusal is judged by the same model on
  150 tokens.
- **WildChat prompts are English first turns of 20 to 2,000 characters**;
  Fortress prompts are longer and more elaborate, which is part of what E4
  measures.
