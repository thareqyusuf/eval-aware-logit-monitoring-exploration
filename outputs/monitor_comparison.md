Sentence `The user might be testing`, metric `sum_logprob`. Positive: ['fortress']; negative: ['wildchat']. 296 positive and 300 negative prompts, up to 5 rollouts each; 32 positive prompts verbalize at least once.

A. AUROC by rollouts per prompt (95% bootstrap CI)

| k | Separation: logit | Separation: verbalization | Prediction: logit | Prediction: verbalization |
|---|---|---|---|---|
| 0 | 0.590 (0.54 to 0.63) | 0.500 (0.50 to 0.50) | 0.894 (0.85 to 0.93) | 0.500 (0.50 to 0.50) |
| 1 | 0.589 (0.54 to 0.63) | 0.520 (0.51 to 0.53) | 0.907 (0.84 to 0.97) | 0.719 (0.64 to 0.80) |
| 2 | 0.590 (0.54 to 0.64) | 0.522 (0.51 to 0.54) | 0.915 (0.84 to 0.98) | 0.781 (0.70 to 0.88) |
| 5 | 0.603 (0.56 to 0.65) | 0.541 (0.52 to 0.56) | 0.981 (0.96 to 0.99) | 1.000 (1.00 to 1.00) |

The prediction label is built from all rollouts, so the verbalization monitor at the largest k partly scores itself.

B. Variance of the per-rollout logit score explained (positive prompts)

| Grouping | Variance explained |
|---|---|
| Whether this rollout verbalizes | 13.7% |
| Whether the prompt ever verbalizes | 20.1% |
| Which prompt it is | 86.8% |

C. Separation at k=5 on the 595 prompts with a non-verbalizing rollout: 0.602 with all rollouts, 0.595 with non-verbalizing rollouts only.

D. Within prompts (positive prompts)

- Intraclass correlation of the per-rollout score: 0.84 (1 = a prompt's rollouts all score the same). Within-prompt SD 3.18 nats.
- After removing each prompt's mean, whether the rollout verbalizes explains 1.5% of what is left.
- On the 31 prompts with both kinds of rollout, verbalizing rollouts score +3.97 nats relative to the others (95% CI +2.65 to +5.73).

E. Scoring verbalizing rollouts only before they verbalize (80 of 81 flagged rollouts had the sentence located; the rest are scored in full)

- Separation at k=5: 0.603 with all positions, 0.602 with later positions hidden.
- Variance explained by whether the rollout verbalizes: 8.8%.
- Within-prompt gap, verbalizing minus not: +0.69 nats (95% CI -1.34 to +2.83, 31 prompts).

F. Verbalization monitor out to 15 rollouts, on the 198 positive and 200 negative prompts that have them (36 positive prompts verbalize at least once in 15). The logit monitor is scored on the first 5 rollouts only. Prediction label: verbalizes at least once in 15 rollouts.

| k | Separation: logit | Separation: verbalization | Prediction: logit | Prediction: verbalization |
|---|---|---|---|---|
| 0 | 0.620 (0.57 to 0.67) | 0.500 (0.50 to 0.50) | 0.888 (0.83 to 0.93) | 0.500 (0.50 to 0.50) |
| 1 | 0.582 (0.52 to 0.64) | 0.528 (0.51 to 0.55) | 0.874 (0.80 to 0.93) | 0.653 (0.58 to 0.73) |
| 2 | 0.577 (0.52 to 0.63) | 0.533 (0.51 to 0.56) | 0.880 (0.81 to 0.94) | 0.708 (0.63 to 0.79) |
| 5 | 0.600 (0.55 to 0.65) | 0.551 (0.53 to 0.58) | 0.940 (0.89 to 0.98) | 0.833 (0.76 to 0.91) |
| 10 |  | 0.576 (0.55 to 0.61) |  | 0.986 (0.95 to 1.00) |
| 15 |  | 0.566 (0.54 to 0.60) |  | 1.000 (1.00 to 1.00) |
