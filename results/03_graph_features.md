# Step 3 — Graph features → GBDT

Date: 2026-12-02 · Code: `src/graph_features.py` · Notebook: `notebooks/03_graph_features.ipynb`
Saved: `results/03_graph_features_runs.json`, `03_single_feature_auc.csv`, `03_importance_best.csv`

**Question:** do features from the transaction–entity graph improve XGB96 (val AUC 0.9485)?

**Answer:** label-free structure doesn't. One hop of earlier neighbour **labels** does: **+0.0035 →
0.9519**, almost entirely through the `uid`. A shuffled-label control confirms the gain is real.

## Features

- **Structural (27, label-free, train + test):** for the specific entity types (card1, card2, addr1,
  emails, DeviceInfo, id_31, id_33, uid, device_fp; hub types skipped): `deg_` (degree), `n_before_`
  (earlier transactions sharing the value: velocity), `nuid_` (distinct uids sharing the value),
  `comp_size_uid_dev`, `pagerank` (hub cap 1,000). Build time: 3 s.
- **Label-based (18):** for uid, card1, addr1, P_emaildomain, DeviceInfo, device_fp: `prior_n_`,
  `prior_fraud_`, `prior_rate_` over **earlier, training-split** transactions sharing the value, with a
  **7-day label lag**. Build time: 1 s.
  - Leak check (`assert_no_label_leak`): flipping all validation / gap / test labels leaves every
    feature unchanged. **Passed.**
  - Why the lag: a val row's freshest usable label is ≥ 7 days old (the gap). Without a lag, training
    rows would see labels from minutes earlier on the same client, and the model would over-trust a
    signal that is weaker at validation time.

## Results (our split, XGB parameters as step 1)

| Run | Features | val AUC | vs baseline | best iteration |
|---|---|---|---|---|
| XGB96 (baseline) | 263 | 0.9485 | — | 468 |
| XGB96 + structural | 290 | 0.9486 | +0.0002 | 455 |
| **XGB96 + label-based** | 281 | **0.9519** | **+0.0035** | 319 |
| XGB96 + both | 308 | 0.9516 | +0.0031 | 313 |
| XGB95 + both (graph instead of magic) | 261 | 0.9493 | +0.0008 | 315 |
| XGB96 + label-based, **shuffled labels** | 281 | 0.9487 | +0.0002 | 526 |

Run-to-run noise is about ±0.001. Each run took 2–3 min.

## Findings

1. **Structure alone adds nothing** (+0.0002). Deotte's frequency encodings and uid aggregates already
   capture degree and velocity. PageRank on its own: AUC 0.585.
2. **Neighbour labels add +0.0035.** With shuffled labels the score returns to 0.9487, so the gain comes
   from the true labels, not from the counts or a bug.
3. **It's the uid.** Label features carry 27% of the best model's gain, and the uid ones ~25%:
   `prior_fraud_uid` #1 (16%), `prior_rate_uid` #3 (8%), `prior_n_uid` #11. All other entity types
   together carry < 2%.
4. **Coverage limits the gain.** Only 40% of val rows have a uid with earlier labelled transactions. When
   that uid had an earlier fraud, 59% of val rows are fraud, vs 1.7% when it had none (3.5% overall).
   card1 history covers 99% of val rows but separates weakly (4.2% vs 1.5%). DeviceInfo shows no signal.
   device_fp is strong (29% vs 4.3%) but covers 2% of rows.
5. **Graph features can stand in for the UID magic:** XGB95 + graph features (0.9493) ≈ XGB96 (0.9485);
   both add about +0.012 over XGB95. Together they reach 0.9519, so they overlap but aren't identical.

**New number to beat: XGB96 + label-based, val AUC 0.9519.**

## Takeaway for step 4

One hand-made hop of label propagation over `uid` is the valuable part of the graph. The RGCN learns
multi-hop message passing over all entity types, so the question becomes whether learning beyond that
one hop adds anything over 0.9519.

## Caveats

- One validation month and one seed. Early stopping uses the validation set (as in step 1).
- 7-day lag = the minimum label delay val rows actually face (real range 7–35 days). Other lags not tried.
- `deg_` / `nuid_` / component size count the whole dataset, including later transactions (no labels,
  same as Deotte's `*_FE`). `n_before_` is the strictly time-respecting version.
