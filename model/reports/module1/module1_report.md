# Module 1 - Preprocessing report

Generated: 2026-12-23T12:12:38.310940+00:00
Configuration fingerprint: `ee42011ba582bcb8d6753f49a300d29592cfd21888ee7e623053e6e387bfc51b`

## Splits

| split | events | share | users | items | start | end |
|---|---:|---:|---:|---:|---|---|
| train | 6,453,633 | 70.00% | 774,827 | 108,982 | 2019-10-01T00:00:00+00:00 | 2019-10-06T10:38:53+00:00 |
| val | 1,382,921 | 15.00% | 221,114 | 71,538 | 2019-10-06T10:38:54+00:00 | 2019-10-07T14:24:05+00:00 |
| test | 1,382,939 | 15.00% | 228,075 | 69,819 | 2019-10-07T14:24:06+00:00 | 2019-10-08T15:42:15+00:00 |

Cutoffs: train < `2019-10-06T10:38:54+00:00` <= val < `2019-10-07T14:24:06+00:00` <= test.

## Cold start relative to train

| split | users unseen | items unseen | events on unseen items |
|---|---:|---:|---:|
| val | 131,938 (59.67%) | 4,808 (6.72%) | 0.67% |
| test | 148,562 (65.14%) | 3,609 (5.17%) | 0.94% |

## Text features (TF-IDF, fitted on train items only)

- Vocabulary size: 2,787
- Training documents: 108,982 (108,969 with usable text)
- Catalogue rows without in-vocabulary tokens: 26 (0.02%)
- Most frequent tokens: cat1_electronics, cat1_appliances, cid_2053013553559896320, cat1_apparel, cat2_kitchen, cat1_computers, cat2_clocks, cat2_shoes, cid_2053013561579406080, cat1_furniture, cat1_construction, cat1_kids

## Price features (fitted on train-linked products only)

- Imputation value (median): 77.1400
- log1p applied: True
- RobustScaler centering: disabled
- RobustScaler center / scale: disabled / 1.9079
- Missing prices in training slice: 0

## Fused item matrix

- Shape: 117,286 products x 2,788 features
- Non-zero entries: 460,782 (density 0.001409)
- Rows without signal: 0 (0.00%)
- Mean price share of row norm: 0.3726
- Rows L2-normalised: True
