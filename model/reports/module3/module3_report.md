# Module 3 - Ranking and hidden-test evaluation

Generated: 2026-12-23T11:55:00.656789+00:00
Configuration fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`
Selected model: **Model 3 - Time-Decayed Weighted Centroid**
Module 2 fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`

## Evaluation protocol

- Evaluation split: `test`
- Events: 1,237,234
- Users in split: 197,717
- Users with a profile: 70,739
- Users sampled: 70,739
- Users scored after seen-item filtering: 60,374
- Users without an unseen target: 0
- Cold-start users (no training profile): 126,978 (64.22%)
- Cold-start events: 686,513 (55.49%)
- Evaluation items absent from training: 5,996
- Evaluation events absent from training: 13,755 (1.11%)
- Seen items excluded from candidates and labels: True

## Ranking metrics

| K | users | HitRate@K | Recall@K | Precision@K | MRR@K | Coverage@K |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 60,374 | 0.0403 | 0.0193 | 0.0096 | 0.0214 | 0.3558 |
| 10 | 60,374 | 0.0627 | 0.0308 | 0.0083 | 0.0243 | 0.5057 |
| 20 | 60,374 | 0.0958 | 0.0499 | 0.0072 | 0.0266 | 0.6636 |

## Diversity and novelty

- Users analysed: 5,000
- Intra-list diversity (1 - mean cosine): 0.0357
- Catalogue coverage: 0.2263
- Distinct categories per list: 1.02 (ratio 0.0510)
- Distinct brands per list: 2.14 (ratio 0.1070)
- Novelty: 16.556 bits

## Sample recommendations

| user_key | rank | product_id | cosine |
|---:|---:|---:|---:|
| -9223190590261031936 | 1 | 6000220 | 0.9380 |
| -9223190590261031936 | 2 | 6000140 | 0.9379 |
| -9223190590261031936 | 3 | 6000259 | 0.9379 |
| -9223190590261031936 | 4 | 6000138 | 0.9378 |
| -9223190590261031936 | 5 | 6000137 | 0.9377 |
| -9223190590261031936 | 6 | 6000258 | 0.9377 |
| -9223190590261031936 | 7 | 6000197 | 0.9377 |
| -9223190590261031936 | 8 | 6000267 | 0.9377 |
| -9223190590261031936 | 9 | 6000146 | 0.9377 |
| -9223190590261031936 | 10 | 6000183 | 0.9377 |

## Timings

- load: 2.53s
- select: 13.06s
- rank: 392.42s
- evaluate: 17.90s
- diversity: 4.15s
