# Module 2 - Profiles, model selection and tuning

Generated: 2026-12-23T12:25:06.710843+00:00
Configuration fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`

## Benchmark protocol

- Users sampled: 15,000
- Users scored: 12,431
- Validation windows: 3
- Selection cut-off: K = 10
- Seen items excluded from candidates and labels: True

## Model comparison (mean over validation windows)

| model | Recall@K mean | Recall@K std | HitRate@K mean | Recall overall | HitRate overall |
|---|---:|---:|---:|---:|---:|
| Model 3 - Time-Decayed Weighted Centroid | 0.0300 | 0.0037 | 0.0570 | 0.0297 | 0.0626 |
| Model 2 - Interaction-Weighted Centroid | 0.0286 | 0.0029 | 0.0540 | 0.0284 | 0.0591 |
| Model 1 - Unweighted Centroid | 0.0259 | 0.0034 | 0.0494 | 0.0258 | 0.0541 |

**Winner:** Model 3 - Time-Decayed Weighted Centroid

Selection rule: max mean Recall@K, then mean HitRate@K, then min Recall std.

## Winner by validation window

| window | users | HitRate@K | Recall@K | Precision@K | MRR@K |
|---:|---:|---:|---:|---:|---:|
| 0 | 4,661 | 0.0654 | 0.0352 | 0.0083 | 0.0262 |
| 1 | 4,703 | 0.0576 | 0.0282 | 0.0072 | 0.0214 |
| 2 | 5,147 | 0.0478 | 0.0266 | 0.0059 | 0.0181 |

## Optuna tuning

- Study: `module2_centroid` (12 completed trials)
- Best trial: 9
- Best recall@10: 0.039477
- Best parameters: `{'max_features': 4000, 'ngram_range': [1, 1], 'min_df': 2, 'price_weight': 0.832208, 'decay_rate_per_hour': 0.11259801, 'count_transform': 'log1p', 'event_weights': {'1': 0.022138, '2': 0.050461, '4': 1.0}}`

## Final profile matrix

- Users: 774,827
- Features: 2,788
- Mean items per user: 4.87
- Mean profile non-zeros per user: 7.64
- Empty profiles: 0
- Catalogue matrix non-zeros: 460,782

## Decay

- λ = 0.112598 per hour
- Half-life: 6.16 hours
- Weight after 24 h: 0.0670

## Timings

- load: 5.30s
- benchmark: 292.30s
- tune: 378.54s
- rebuild: 12.67s
