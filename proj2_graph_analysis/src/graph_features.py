"""Step 3: graph-derived features for the GBDT baseline.

Built on the step-2 graph (`src.graph`, cached in data/processed/graph_*.parquet). Step 2 showed
that connected components of raw columns are not clients, so the features here are mostly
**local**: they look at a transaction's own entities (1 hop) and at the transactions that share
them (2 hops: transaction -> entity -> other transactions).

Two families, with very different leakage risk:

1. Structural (label-free). Uses only who-links-to-what, over train + test, like Deotte's
   frequency encodings. Safe to compute on everything.
     deg_<etype>        how many transactions use this transaction's entity value
     n_before_<etype>   how many *earlier* transactions used it (velocity; time-aware)
     nuid_<etype>       how many distinct clients (uids) use this entity value
                        (a device shared by 40 clients looks different from one used by 1)
     comp_size_uid_dev  size of the uid+device component (step-2 variant F)
     pagerank           PageRank score on the hub-capped transaction–entity graph

2. Label-based (leakage-sensitive). For each entity value: how many labelled transactions
   used it *before* this one, and how many of them were fraud.
     prior_n_<etype>, prior_fraud_<etype>, prior_rate_<etype>
   Rules, enforced in `label_features`:
     * only labels from `label_mask` rows (the training split) are ever read;
       validation, gap and test labels are never used;
     * a label becomes usable `lag_days` after its transaction (fraud labels arrive late in
       real life; it also keeps train and validation rows comparable, see the notebook);
     * a transaction never sees its own label (strictly earlier, plus the lag).
   `assert_no_label_leak` checks the first rule mechanically.

Missing values are -1, matching the baseline's `missing=-1`.
"""
import numpy as np
import pandas as pd
from scipy import sparse

from src.graph import components

SECONDS_PER_DAY = 86400

# Step 2: these entity types are hubs (a few values cover most transactions) and say little
# about who is paying. They are left out of feature computations by default.
HUB_ETYPES = ["card3", "card4", "card5", "card6", "addr2", "DeviceType", "id_30"]
# More specific entity types used for features.
SPECIFIC_ETYPES = ["card1", "card2", "addr1", "P_emaildomain", "R_emaildomain",
                   "DeviceInfo", "id_31", "id_33", "uid", "device_fp"]
# Entity types for "how many distinct clients share this value".
NUID_ETYPES = ["card1", "addr1", "P_emaildomain", "DeviceInfo", "device_fp"]
# Entity types for label-based (earlier fraud) features.
LABEL_ETYPES = ["uid", "card1", "addr1", "P_emaildomain", "DeviceInfo", "device_fp"]


# ---------------------------------------------------------------- helpers
def entity_of(edges, n_tx, etype) -> np.ndarray:
    """Entity id of each transaction for one entity type (-1 if the value is missing).

    Every transaction has at most one value per type, so this is a plain lookup array.
    """
    out = np.full(n_tx, -1, dtype=np.int64)
    e = edges[edges["etype"] == etype]
    out[e["tx"].to_numpy()] = e["entity"].to_numpy()
    return out


def earlier_sums(ent, t_query, ev_mask, t_event, y_event):
    """For every row i with ent[i] >= 0, over event rows j with the same entity and
    t_event[j] < t_query[i] (strictly earlier): return (count of j, sum of y_event[j]).

    Implemented as one sort-and-cumsum pass: queries and events are merged, sorted by
    (entity, time, queries-before-events-at-equal-time), and counted with cumulative sums
    that restart at each entity. Rows with ent = -1 get (-1, -1).
    """
    n = len(ent)
    q = np.flatnonzero(ent >= 0)
    e = np.flatnonzero(ev_mask & (ent >= 0))
    ents = np.concatenate([ent[q], ent[e]])
    times = np.concatenate([t_query[q], t_event[e]]).astype(np.float64)
    kind = np.concatenate([np.zeros(len(q), np.int8), np.ones(len(e), np.int8)])
    yv = np.concatenate([np.zeros(len(q)), np.asarray(y_event, dtype=np.float64)[e]])

    order = np.lexsort((kind, times, ents))  # last key is the primary sort key
    ents_s, kind_s, y_s = ents[order], kind[order], yv[order]
    cnt_excl = np.cumsum(kind_s) - kind_s      # events strictly before this position
    fr_excl = np.cumsum(y_s) - y_s
    starts = np.r_[0, np.flatnonzero(np.diff(ents_s)) + 1]
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(ents_s)]))
    cnt = cnt_excl - cnt_excl[starts][group]   # restart the count at each entity
    fr = fr_excl - fr_excl[starts][group]

    is_q = kind_s == 0
    rows = q[order[is_q]]                      # order < len(q) exactly for query items
    count = np.full(n, -1.0)
    frauds = np.full(n, -1.0)
    count[rows] = cnt[is_q]
    frauds[rows] = fr[is_q]
    return count, frauds


def pagerank(edges, entities, n_tx, etypes, max_degree=1000, alpha=0.85, iters=30):
    """PageRank of transaction nodes on the (hub-capped) transaction–entity graph.

    PageRank = where a random walker spends its time if it keeps hopping along edges
    (transaction -> entity -> transaction ...) and, with probability 1 - alpha, jumps to a
    random node. A transaction scores high when its entities are well used, and those
    entities' transactions are in turn well connected. On a bipartite graph it's largely
    a smoothed degree, so we keep it mainly to test whether it adds anything over deg_*.
    Returned scaled by the number of nodes (1.0 = average).
    """
    keep = entities["etype"].isin(etypes).to_numpy() & (entities["degree"] <= max_degree).to_numpy()
    e = edges[keep[edges["entity"].to_numpy()]]
    n = n_tx + len(entities)
    a, b = e["tx"].to_numpy(), n_tx + e["entity"].to_numpy()
    A = sparse.csr_matrix((np.ones(2 * len(e), np.float32),
                           (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    dangling = deg == 0
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        # mass on isolated nodes is spread uniformly, like the teleport
        r = alpha * (A @ (r * inv)) + (alpha * r[dangling].sum() + 1 - alpha) / n
    return (r[:n_tx] * n).astype(np.float32)


# ---------------------------------------------------------------- feature families
def structural_features(tx, edges, entities, etypes=SPECIFIC_ETYPES,
                        nuid_etypes=NUID_ETYPES, pagerank_cap=1000) -> pd.DataFrame:
    """Label-free graph features for every transaction (train + test)."""
    n_tx = len(tx)
    t = tx["TransactionDT"].to_numpy()
    degree = entities["degree"].to_numpy()
    uid = entity_of(edges, n_tx, "uid")
    feats = {}
    for etype in etypes:
        ent = entity_of(edges, n_tx, etype)
        feats[f"deg_{etype}"] = np.where(ent >= 0, degree[np.maximum(ent, 0)], -1)
        # earlier transactions (any split, labels unused) sharing the value: velocity
        feats[f"n_before_{etype}"], _ = earlier_sums(
            ent, t, np.ones(n_tx, bool), t, np.zeros(n_tx))
    for etype in nuid_etypes:
        ent = entity_of(edges, n_tx, etype)
        both = (ent >= 0) & (uid >= 0)
        pairs = pd.DataFrame({"ent": ent[both], "uid": uid[both]}).drop_duplicates()
        n_uids = pairs.groupby("ent").size()
        feats[f"nuid_{etype}"] = pd.Series(ent).map(n_uids).fillna(-1).to_numpy()
    comp = components(edges, entities, n_tx, etypes=["uid", "device_fp"], max_degree=100)
    feats["comp_size_uid_dev"] = np.bincount(comp)[comp]
    feats["pagerank"] = pagerank(edges, entities, n_tx, etypes, max_degree=pagerank_cap)
    return pd.DataFrame(feats).astype(np.float32)


def label_features(tx, edges, label_mask, etypes=LABEL_ETYPES, lag_days=7, y=None) -> pd.DataFrame:
    """Earlier-fraud features per entity type, using only labels of `label_mask` rows.

    label_mask: boolean array, True for rows whose label may be used (the training split).
    lag_days:   a label is usable only from TransactionDT + lag_days onwards.
    y:          labels to use (default tx['isFraud']); pass shuffled labels for the sanity check.
    """
    n_tx = len(tx)
    label_mask = np.asarray(label_mask, dtype=bool)
    y = tx["isFraud"].to_numpy() if y is None else np.asarray(y, dtype=float)
    y = np.where(label_mask, y, 0.0)   # labels outside the mask are zeroed and never read
    t = tx["TransactionDT"].to_numpy().astype(np.float64)
    t_avail = t + lag_days * SECONDS_PER_DAY
    feats = {}
    for etype in etypes:
        ent = entity_of(edges, n_tx, etype)
        n, fraud = earlier_sums(ent, t, label_mask, t_avail, y)
        feats[f"prior_n_{etype}"] = n
        feats[f"prior_fraud_{etype}"] = fraud
        feats[f"prior_rate_{etype}"] = np.where(n > 0, fraud / np.maximum(n, 1), -1)
    return pd.DataFrame(feats).astype(np.float32)


def assert_no_label_leak(tx, edges, label_mask, **kwargs):
    """Recompute label features after flipping every label *outside* label_mask.

    If any feature value changes, some feature read a validation / gap / test label: raise.
    """
    label_mask = np.asarray(label_mask, dtype=bool)
    y = tx["isFraud"].to_numpy()
    y_flipped = np.where(label_mask, y, 1 - np.nan_to_num(y))
    a = label_features(tx, edges, label_mask, **kwargs)
    b = label_features(tx, edges, label_mask, y=y_flipped, **kwargs)
    if not a.equals(b):
        bad = [c for c in a.columns if not a[c].equals(b[c])]
        raise AssertionError(f"label leak: features changed when non-train labels changed: {bad}")
    return True
