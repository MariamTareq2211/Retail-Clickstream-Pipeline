# Module 3 - Ranking and hidden-test evaluation

Generated: 2026-12-23T12:33:23.991970+00:00
Configuration fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`
Selected model: **Model 3 - Time-Decayed Weighted Centroid**
Module 2 fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`

## Evaluation protocol

- Evaluation split: `test`
- Events: 1,382,939
- Users in split: 228,075
- Users with a profile: 79,513
- Users sampled: 79,513
- Users scored after seen-item filtering: 69,018
- Users without an unseen target: 0
- Cold-start users (no training profile): 148,562 (65.14%)
- Cold-start events: 776,945 (56.18%)
- Evaluation items absent from training: 3,609
- Evaluation events absent from training: 13,003 (0.94%)
- Seen items excluded from candidates and labels: True

## Ranking metrics

| K | users | HitRate@K | Recall@K | Precision@K | MRR@K | Coverage@K |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 69,018 | 0.0378 | 0.0178 | 0.0090 | 0.0204 | 0.3851 |
| 10 | 69,018 | 0.0573 | 0.0285 | 0.0075 | 0.0230 | 0.5276 |
| 20 | 69,018 | 0.0880 | 0.0464 | 0.0065 | 0.0251 | 0.6700 |

## Diversity and novelty

- Users analysed: 5,000
- Intra-list diversity (1 - mean cosine): 0.0081
- Catalogue coverage: 0.2203
- Distinct categories per list: 1.03 (ratio 0.0517)
- Distinct brands per list: 1.64 (ratio 0.0819)
- Novelty: 16.767 bits

## Sample recommendations

| user_key | rank | product_id | cosine |
|---:|---:|---:|---:|
| -9223190590261031936 | 1 | 6000220 | 0.9938 |
| -9223190590261031936 | 2 | 6000140 | 0.9936 |
| -9223190590261031936 | 3 | 6000259 | 0.9936 |
| -9223190590261031936 | 4 | 6000138 | 0.9935 |
| -9223190590261031936 | 5 | 6000137 | 0.9932 |
| -9223190590261031936 | 6 | 6000197 | 0.9931 |
| -9223190590261031936 | 7 | 6000258 | 0.9931 |
| -9223190590261031936 | 8 | 6000267 | 0.9931 |
| -9223190590261031936 | 9 | 6000146 | 0.9930 |
| -9223190590261031936 | 10 | 6000183 | 0.9930 |

## Timings

- load: 2.00s
- select: 17.11s
- rank: 446.77s
- evaluate: 21.24s
- diversity: 4.31s
