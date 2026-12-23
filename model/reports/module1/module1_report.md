# Module 1 - Preprocessing report

Generated: 2026-12-23T00:49:50.863221+00:00
Configuration fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`

## Splits

| split | events | share | users | items | start | end |
|---|---:|---:|---:|---:|---|---|
| train | 5,773,660 | 70.00% | 709,231 | 106,481 | 2019-10-01T00:00:00+00:00 | 2019-10-05T18:10:45+00:00 |
| val | 1,237,212 | 15.00% | 191,138 | 67,025 | 2019-10-05T18:10:46+00:00 | 2019-10-06T18:15:30+00:00 |
| test | 1,237,234 | 15.00% | 197,717 | 70,295 | 2019-10-06T18:15:31+00:00 | 2019-10-07T23:59:59+00:00 |

Cutoffs: train < `2019-10-05T18:10:46+00:00` <= val < `2019-10-06T18:15:31+00:00` <= test.

## Cold start relative to train

| split | users unseen | items unseen | events on unseen items |
|---|---:|---:|---:|
| val | 117,028 (61.23%) | 4,317 (6.44%) | 0.61% |
| test | 126,978 (64.22%) | 5,996 (8.53%) | 1.11% |

## Text features (TF-IDF, fitted on train items only)

- Vocabulary size: 2,775
- Training documents: 106,481 (106,469 with usable text)
- Catalogue rows without in-vocabulary tokens: 26 (0.02%)
- Most frequent tokens: cat1_electronics, cat1_appliances, cid_2053013553559896320, cat1_apparel, cat2_kitchen, cat1_computers, cat2_clocks, cat2_shoes, cid_2053013561579406080, cat1_furniture, cat1_construction, cat1_kids

## Price features (fitted on train-linked products only)

- Imputation value (median): 77.2200
- log1p applied: True
- RobustScaler centering: disabled
- RobustScaler center / scale: disabled / 1.9041
- Missing prices in training slice: 0

## Fused item matrix

- Shape: 117,286 products x 2,776 features
- Non-zero entries: 460,755 (density 0.001415)
- Rows without signal: 0 (0.00%)
- Mean price share of row norm: 0.3735
- Rows L2-normalised: True
