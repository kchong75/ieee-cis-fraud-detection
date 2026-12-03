# Step 2 — Graph construction + EDA

Date: 2026-12-02 · Code: `src/graph.py` · Notebook: `notebooks/02_graph_eda.ipynb`
Saved graph: `data/processed/graph_{tx,edges,entities}.parquet` (~84 MB)

**Question:** if transactions are linked through the cards, addresses, emails and devices they
share, do connected components recover the winners' client id (UID)? Does fraud cluster in them?

**Answer: no.** Components built from shared raw values are either one giant blob or isolated
transactions. The UID (an AND key) is what groups clients and fraud.

## The graph

- Heterogeneous bipartite graph over train + test: **1,097,231 transaction nodes, 446,364 entity
  nodes, 11,860,326 edges** (~11 per transaction).
- 17 entity types: 15 raw columns (`card1–6, addr1–2, P/R_emaildomain, DeviceType, DeviceInfo,
  id_30, id_31, id_33`) + 2 combined AND keys (`uid` = card1|addr1|d1_date,
  `device_fp` = DeviceInfo|id_30|id_31|id_33|id_19|id_20). The lists were hand-picked (identity-like
  columns only, no measurements).
- **Hubs:** `card3=150` and `addr2=87` each touch 87% of transactions, `card6=debit` 75%,
  `card4=visa` 66%, `P_emaildomain=gmail.com` 40%.
- **Specific identifiers:** `uid` has 350k values (median degree 1, 58% seen once, max 1,602).
  `device_fp` has 74k values (70% seen once; the top value is a stock Windows/Edge office setup, 875 tx).
- Links per transaction are bimodal: 9–11 (~75%, no identity row) vs 16–17 (with device info).
  Device links cover only about a quarter of transactions.

## Components

| Variant | largest_share | tx_alone | typical_size | fraud_grouped | homogeneity | completeness | ARI vs uid |
|---|---|---|---|---|---|---|---|
| A raw, no cap | 1.000 | 0.00 | 1,097,231 | 0.000 | 0.00 | 1.00 | 0.000 |
| B raw, cap 10k | 0.889 | 0.10 | 866,210 | 0.004 | 0.12 | 0.85 | 0.000 |
| C raw, cap 1k | 0.418 | 0.51 | 191,227 | 0.019 | 0.62 | 0.88 | 0.000 |
| D raw, cap 100 | 0.073 | 0.80 | 5,807 | 0.039 | 0.94 | 0.89 | 0.001 |
| E uid only | 0.002 | 0.31 | 12 | **0.449** | 1.00 | 1.00 | 1.000 |
| F uid + device, cap 100 | 0.050 | 0.29 | 2,746 | 0.428 | 0.95 | 0.995 | 0.006 |

`fraud_grouped` = share of all train frauds in a component with ≥ 2 labelled transactions and fraud
rate > 50%. `tx_alone` = share of transactions with no surviving link. Metric definitions:
`G.describe_partition`.

## Findings

1. **Hubs glue everything.** With all raw columns linked, the whole dataset is one component.
2. **Raw-value components ≠ clients.** Linking is OR and transitive. Hub caps ≥ 1k leave a giant
   component (42–89% of transactions). A cap of 100 breaks it, but 80% of transactions lose every link,
   one component still holds 79,781 transactions spanning 28,794 uids, and only 65.5% of uids stay in
   one component. ARI ≈ 0 for every cap.
3. **No fraud clustering in raw components:** at cap 100 the fraud rate is a flat 2–3% across all
   component sizes (6.7% in the giant one).
4. **The UID groups fraud:** 45% of train frauds sit in a uid with other fraud, vs ≤ 4% for raw
   variants. Per-uid fraud rates are bimodal: most uids at 0, ~400 uids with ≥ 5 labelled transactions
   at 100% fraud. That's the per-client labelling.
5. **Devices chain uids:** adding `device_fp` creates a 55k-transaction component, and
   `fraud_grouped` drops 0.449 → 0.428, so device links mix different clients slightly more often
   than they find the same one.
6. `purity` vs chance: every capped variant is 0.13–0.21 above chance, so even raw groups carry a little
   label signal. But purity averages over components of very different sizes and doesn't rank the
   variants; `fraud_grouped` does.

## Implications

- **Step 3 (graph features → GBDT):** use local neighbourhood features (counts and *earlier,
  train-split* fraud rates of the same uid / card1 / device), not component membership.
- **Step 4 (RGCN):** use `uid` as a node type, and drop or cap hub types (card3/4/6, addr2,
  DeviceType) so message passing doesn't average over most of the dataset.

## Caveats

- Entity lists are hand-picked. A profile showed device columns are only ~50–75% stable within a uid
  (users change devices, or a uid mixes people), and `id_02` is a measurement (0% stable).
- Fraud statistics use train labels for exploration only; no features were built here.
