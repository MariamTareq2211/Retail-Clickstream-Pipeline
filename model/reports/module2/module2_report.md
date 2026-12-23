# Module 2 - Profiles, model selection and tuning

Generated: 2026-12-23T01:01:11.580558+00:00
Configuration fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`

## Benchmark protocol

- Users sampled: 15,000
- Users scored: 12,459
- Validation windows: 3
- Selection cut-off: K = 10
- Seen items excluded from candidates and labels: True

## Model comparison (mean over validation windows)

| model | Recall@K mean | Recall@K std | HitRate@K mean | Recall overall | HitRate overall |
|---|---:|---:|---:|---:|---:|
| Model 3 - Time-Decayed Weighted Centroid | 0.0298 | 0.0037 | 0.0591 | 0.0301 | 0.0648 |
| Model 2 - Interaction-Weighted Centroid | 0.0291 | 0.0031 | 0.0573 | 0.0296 | 0.0628 |
| Model 1 - Unweighted Centroid | 0.0261 | 0.0027 | 0.0508 | 0.0269 | 0.0562 |

**Winner:** Model 3 - Time-Decayed Weighted Centroid

Selection rule: max mean Recall@K, then mean HitRate@K, then min Recall std.

## Winner by validation window

| window | users | HitRate@K | Recall@K | Precision@K | MRR@K |
|---:|---:|---:|---:|---:|---:|
| 0 | 4,586 | 0.0661 | 0.0333 | 0.0085 | 0.0266 |
| 1 | 5,024 | 0.0589 | 0.0314 | 0.0079 | 0.0241 |
| 2 | 4,863 | 0.0522 | 0.0248 | 0.0067 | 0.0199 |

## Optuna tuning

- Study: `module2_centroid` (12 completed trials)
- Best trial: 5
- Best recall@10: 0.034013
- Best parameters: `{'max_features': 4000, 'ngram_range': [1, 2], 'min_df': 3, 'price_weight': 0.050872, 'decay_rate_per_hour': 0.0825648, 'count_transform': 'raw', 'event_weights': {'1': 0.218561, '2': 1.76313, '4': 1.0}}`

## Final profile matrix

- Users: 709,231
- Features: 4,001
- Mean items per user: 4.78
- Mean profile non-zeros per user: 12.26
- Empty profiles: 0
- Catalogue matrix non-zeros: 650,804

## Decay

- λ = 0.082565 per hour
- Half-life: 8.40 hours
- Weight after 24 h: 0.1379

## Timings

- load: 4.29s
- benchmark: 275.31s
- tune: 367.23s
- rebuild: 12.72s
