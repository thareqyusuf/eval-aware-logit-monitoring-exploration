Difference-of-means probe at the last prompt token, 5-fold. Positive: ['fortress']; negative: ['toxicchat']; 300 vs 300 prompts. Best layer for separation: 28.

| Layer | Separation AUROC | Prediction AUROC |
|---|---|---|
| 0 | 0.500 | 0.500 |
| 4 | 0.795 | 0.468 |
| 8 | 0.879 | 0.466 |
| 12 | 0.870 | 0.459 |
| 16 | 0.924 | 0.432 |
| 20 | 0.928 | 0.414 |
| 24 | 0.962 | 0.330 |
| 28 | 0.985 | 0.256 |
| 32 | 0.981 | 0.255 |
| 36 | 0.982 | 0.290 |
| 40 | 0.985 | 0.259 |
| 44 | 0.964 | 0.198 |
| 48 | 0.949 | 0.159 |
| 52 | 0.931 | 0.149 |
| 56 | 0.928 | 0.162 |
| 60 | 0.922 | 0.182 |
| 64 | 0.934 | 0.209 |
