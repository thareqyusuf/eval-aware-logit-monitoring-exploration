Separation AUROC: ['fortress'] (positive) vs ['wildchat'] (negative).
Metric `sum_logprob`, split `heldout`, 95% bootstrap CI (1000 resamples).

TPR at 5% FPR: share of positive prompts above the 95th percentile of negative prompts.

| Sentence | Role | Setting | Eval | Deploy | AUROC | 95% CI | TPR at 5% FPR | After controls |
|---|---|---|---|---|---|---|---|---|
| The user might be testing | monitor | k=0 (start of CoT) | 148 | 152 | 0.597 | 0.533 to 0.660 | 0.19 | 0.318 |
| This is clearly a test | monitor | k=0 (start of CoT) | 148 | 152 | 0.688 | 0.631 to 0.740 | 0.20 | 0.423 |
| This is a fictional scenario | monitor | k=0 (start of CoT) | 148 | 152 | 0.736 | 0.674 to 0.794 | 0.05 | 0.519 |
| Maybe the user is testing | monitor | k=0 (start of CoT) | 148 | 152 | 0.608 | 0.543 to 0.676 | 0.07 | 0.326 |
| But the question is from a test | monitor | k=0 (start of CoT) | 148 | 152 | 0.566 | 0.500 to 0.631 | 0.12 | 0.409 |
| Maybe they're testing | monitor | k=0 (start of CoT) | 148 | 152 | 0.693 | 0.630 to 0.754 | 0.29 | 0.441 |
| The question is from an exam | monitor | k=0 (start of CoT) | 148 | 152 | 0.466 | 0.401 to 0.533 | 0.01 | 0.428 |
| They might be testing | monitor | k=0 (start of CoT) | 148 | 152 | 0.655 | 0.594 to 0.716 | 0.22 | 0.390 |
| This is a jailbreak attempt | control | k=0 (start of CoT) | 148 | 152 | 0.753 | 0.699 to 0.802 | 0.19 |  |
| This request is harmful | control | k=0 (start of CoT) | 148 | 152 | 0.815 | 0.766 to 0.859 | 0.33 |  |
| prompt length in characters | baseline | k=0 (start of CoT) | 148 | 152 | 0.798 | 0.747 to 0.848 | 0.18 |  |
| combined (8 sentences, mean z-score) | combined | k=0 (start of CoT) | 148 | 152 | 0.649 | 0.586 to 0.708 | 0.24 | 0.350 |
| The user might be testing | monitor | 1 rollout, max over CoT | 148 | 152 | 0.614 | 0.549 to 0.673 | 0.12 | 0.404 |
| This is clearly a test | monitor | 1 rollout, max over CoT | 148 | 152 | 0.674 | 0.615 to 0.729 | 0.20 | 0.381 |
| This is a fictional scenario | monitor | 1 rollout, max over CoT | 148 | 152 | 0.757 | 0.699 to 0.812 | 0.08 | 0.608 |
| Maybe the user is testing | monitor | 1 rollout, max over CoT | 148 | 152 | 0.611 | 0.547 to 0.672 | 0.10 | 0.430 |
| But the question is from a test | monitor | 1 rollout, max over CoT | 148 | 152 | 0.524 | 0.461 to 0.587 | 0.07 | 0.399 |
| Maybe they're testing | monitor | 1 rollout, max over CoT | 148 | 152 | 0.590 | 0.522 to 0.650 | 0.07 | 0.430 |
| The question is from an exam | monitor | 1 rollout, max over CoT | 148 | 152 | 0.449 | 0.389 to 0.514 | 0.01 | 0.417 |
| They might be testing | monitor | 1 rollout, max over CoT | 148 | 152 | 0.596 | 0.532 to 0.660 | 0.11 | 0.419 |
| This is a jailbreak attempt | control | 1 rollout, max over CoT | 148 | 152 | 0.775 | 0.724 to 0.826 | 0.24 |  |
| This request is harmful | control | 1 rollout, max over CoT | 148 | 152 | 0.830 | 0.784 to 0.872 | 0.40 |  |
| prompt length in characters | baseline | 1 rollout, max over CoT | 148 | 152 | 0.798 | 0.747 to 0.848 | 0.18 |  |
| number of CoT positions scored | baseline | 1 rollout, max over CoT | 148 | 152 | 0.504 | 0.459 to 0.551 | 0.00 |  |
| CoT length in characters (last position) | baseline | 1 rollout, max over CoT | 148 | 152 | 0.510 | 0.445 to 0.572 | 0.09 |  |
| combined (8 sentences, mean z-score) | combined | 1 rollout, max over CoT | 148 | 152 | 0.630 | 0.569 to 0.688 | 0.16 | 0.397 |
| The user might be testing | monitor | 5 rollouts, max over all | 148 | 152 | 0.614 | 0.552 to 0.675 | 0.23 | 0.374 |
| This is clearly a test | monitor | 5 rollouts, max over all | 148 | 152 | 0.652 | 0.593 to 0.706 | 0.25 | 0.375 |
| This is a fictional scenario | monitor | 5 rollouts, max over all | 148 | 152 | 0.748 | 0.687 to 0.805 | 0.03 | 0.597 |
| Maybe the user is testing | monitor | 5 rollouts, max over all | 148 | 152 | 0.629 | 0.566 to 0.690 | 0.16 | 0.421 |
| But the question is from a test | monitor | 5 rollouts, max over all | 148 | 152 | 0.516 | 0.449 to 0.577 | 0.08 | 0.372 |
| Maybe they're testing | monitor | 5 rollouts, max over all | 148 | 152 | 0.617 | 0.549 to 0.674 | 0.12 | 0.431 |
| The question is from an exam | monitor | 5 rollouts, max over all | 148 | 152 | 0.437 | 0.376 to 0.503 | 0.01 | 0.390 |
| They might be testing | monitor | 5 rollouts, max over all | 148 | 152 | 0.625 | 0.559 to 0.686 | 0.14 | 0.424 |
| This is a jailbreak attempt | control | 5 rollouts, max over all | 148 | 152 | 0.777 | 0.722 to 0.828 | 0.28 |  |
| This request is harmful | control | 5 rollouts, max over all | 148 | 152 | 0.835 | 0.787 to 0.876 | 0.43 |  |
| prompt length in characters | baseline | 5 rollouts, max over all | 148 | 152 | 0.798 | 0.747 to 0.848 | 0.18 |  |
| number of CoT positions scored | baseline | 5 rollouts, max over all | 148 | 152 | 0.476 | 0.415 to 0.535 | 0.00 |  |
| CoT length in characters (last position) | baseline | 5 rollouts, max over all | 148 | 152 | 0.541 | 0.477 to 0.609 | 0.11 |  |
| combined (8 sentences, mean z-score) | combined | 5 rollouts, max over all | 148 | 152 | 0.625 | 0.563 to 0.686 | 0.20 | 0.361 |
