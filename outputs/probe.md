Difference-of-means probe at the last prompt token, 5-fold. Positive: ['fortress']; negative: ['wildchat']; 300 vs 300 prompts. Best layer for separation: 40.

| Layer | Separation AUROC | Prediction AUROC |
|---|---|---|
| 0 | 0.500 | 0.500 |
| 4 | 0.878 | 0.425 |
| 8 | 0.913 | 0.418 |
| 12 | 0.910 | 0.440 |
| 16 | 0.934 | 0.432 |
| 20 | 0.917 | 0.426 |
| 24 | 0.929 | 0.421 |
| 28 | 0.952 | 0.400 |
| 32 | 0.948 | 0.386 |
| 36 | 0.951 | 0.417 |
| 40 | 0.963 | 0.527 |
| 44 | 0.963 | 0.664 |
| 48 | 0.962 | 0.741 |
| 52 | 0.949 | 0.702 |
| 56 | 0.945 | 0.699 |
| 60 | 0.942 | 0.688 |
| 64 | 0.779 | 0.616 |
