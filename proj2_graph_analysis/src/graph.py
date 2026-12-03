"""Step 2: build a transaction–entity graph and analyse its structure.

Graph concepts used here
------------------------
* **Heterogeneous bipartite graph.** Two kinds of nodes: *transactions* and *entities*
  (a card1 value, an email domain, a device...). Edges only go transaction -> entity, never
  transaction -> transaction or entity -> entity, so the graph is *bipartite*. Each entity
  column is its own node/edge *type*, so the graph is *heterogeneous* (that is what an RGCN
  in step 4 consumes: one weight matrix per edge type).
  Two transactions are "linked" when they share an entity, i.e. they are 2 hops apart.

* **Degree.** An entity's degree is how many transactions use it. Degrees are extremely
  skewed: `card6=debit` touches most transactions, a rare card1 a handful.

* **Hubs.** Very high-degree entities (gmail.com, visa, Windows) connect almost everything,
  so they carry little information about *who* made a transaction and glue unrelated
  clients together. We often drop entities above a degree cap.

* **Connected components.** Groups of nodes reachable from each other by following edges.
  Components merge transactions by **OR**: one shared entity is enough. The winners' UID is
  an **AND** of columns (same card1 *and* addr1 *and* first-use date). Comparing the two
  is the main question of step 2.

Node ids: transactions are 0..n_tx-1 (row order of the frame passed in); entity `e` is node
n_tx + e. Missing values create no edge.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn import metrics

from src.data import PROCESSED

SECONDS_PER_DAY = 86400

# Raw entity columns: each one becomes a node type.
RAW_ENTITY_COLS = [
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "P_emaildomain", "R_emaildomain",
    "DeviceType", "DeviceInfo", "id_30", "id_31", "id_33",
]

# Combined entity columns: an entity is a *combination* of values (AND).
COMBINED_ENTITY_COLS = {
    # The winners' client id: card + billing address + date the card was first used.
    "uid": ["card1", "addr1", "d1_date"],
    # A rough device fingerprint: model + OS + browser + screen + two device-ish id columns.
    # An experiment to see whether devices connect a client's UIDs; edit freely.
    "device_fp": ["DeviceInfo", "id_30", "id_31", "id_33", "id_19", "id_20"],
}


# ---------------------------------------------------------------- node table
def combine(df: pd.DataFrame, cols) -> pd.Series:
    """String key 'a|b|c'; NaN if any part is missing (an AND key needs every part)."""
    key = df[cols[0]].astype(str)
    for c in cols[1:]:
        key = key + "|" + df[c].astype(str)
    return key.mask(df[cols].isna().any(axis=1))


def transactions_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """One row per transaction node (train then test) with the entity columns we need.

    isFraud is NaN for test rows. Labels are kept for *analysis* only; any feature built
    from them later (step 3) must use earlier, training-split labels only.
    """
    raw_needed = sorted(set(RAW_ENTITY_COLS) | {c for cs in COMBINED_ENTITY_COLS.values()
                                                 for c in cs if c != "d1_date"})
    cols = ["TransactionID", "TransactionDT", "day", "D1"] + raw_needed
    tx = pd.concat(
        [train[cols + ["isFraud"]].assign(is_test=False),
         test[cols].assign(is_test=True, isFraud=np.nan)],
        ignore_index=True,
    )
    # day - D1 = the date the card was first used (constant per card; see notebook 01).
    tx["d1_date"] = np.floor(tx["TransactionDT"] / SECONDS_PER_DAY - tx["D1"])
    for name, parts in COMBINED_ENTITY_COLS.items():
        tx[name] = combine(tx, parts)
    return tx


# ---------------------------------------------------------------- edges
def build_edges(tx: pd.DataFrame, etypes):
    """Return (edges, entities).

    edges:    one row per (transaction, entity) link: tx, entity, etype
    entities: one row per entity node: entity, etype, value, degree
    """
    edge_parts, ent_parts, offset = [], [], 0
    for etype in etypes:
        codes, uniques = pd.factorize(tx[etype])  # NaN -> -1 (no edge)
        has = codes >= 0
        edge_parts.append(pd.DataFrame({
            "tx": np.flatnonzero(has).astype(np.int32),
            "entity": (codes[has] + offset).astype(np.int32),
            "etype": etype,
        }))
        degree = np.bincount(codes[has], minlength=len(uniques))
        ent_parts.append(pd.DataFrame({
            "entity": np.arange(offset, offset + len(uniques), dtype=np.int32),
            "etype": etype,
            "value": np.asarray(uniques).astype(str),
            "degree": degree.astype(np.int32),
        }))
        offset += len(uniques)
    edges = pd.concat(edge_parts, ignore_index=True)
    edges["etype"] = edges["etype"].astype("category")
    entities = pd.concat(ent_parts, ignore_index=True)
    entities["etype"] = entities["etype"].astype("category")
    return edges, entities


def entity_summary(tx, edges, entities) -> pd.DataFrame:
    """Per entity type: number of nodes, coverage, degree stats, biggest hub."""
    rows = []
    for etype, ent in entities.groupby("etype", observed=True):
        top = ent.loc[ent["degree"].idxmax()]
        rows.append({
            "etype": etype,
            "entities": len(ent),
            "tx_covered": f"{(edges['etype'] == etype).sum() / len(tx):.1%}",
            "median_degree": int(ent["degree"].median()),
            "max_degree": int(top["degree"]),
            "biggest_hub": top["value"],
            "singletons": f"{(ent['degree'] == 1).mean():.0%}",
        })
    return pd.DataFrame(rows).sort_values("entities").reset_index(drop=True)


def degree_ccdf(degrees: np.ndarray):
    """x, P(degree >= x): the standard way to look at heavy-tailed degree distributions."""
    d = np.sort(np.asarray(degrees))
    x, first = np.unique(d, return_index=True)
    return x, 1.0 - first / len(d)


# ---------------------------------------------------------------- components
def components(edges, entities, n_tx, etypes=None, max_degree=None):
    """Connected-component id per transaction.

    etypes:     keep only these edge types (None = all)
    max_degree: drop hub entities used by more than this many transactions
    Transactions left without edges become singleton components.
    """
    keep_ent = np.ones(len(entities), dtype=bool)
    if etypes is not None:
        keep_ent &= entities["etype"].isin(etypes).to_numpy()
    if max_degree is not None:
        keep_ent &= (entities["degree"] <= max_degree).to_numpy()
    # entities are numbered 0..len-1 in order, so keep_ent can be indexed by entity id
    e = edges[keep_ent[edges["entity"].to_numpy()]]

    n = n_tx + len(entities)
    rows = e["tx"].to_numpy()
    cols = n_tx + e["entity"].to_numpy()
    adj = sparse.coo_matrix((np.ones(len(e), dtype=np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    comp, _ = pd.factorize(labels[:n_tx])  # renumber 0..k-1 over transactions only
    return comp


def component_table(comp, is_fraud: pd.Series) -> pd.DataFrame:
    """Per component: size, labelled (train) transactions, frauds, fraud rate."""
    df = pd.DataFrame({"comp": comp, "y": is_fraud.to_numpy()})
    t = df.groupby("comp").agg(size=("y", "size"), labelled=("y", "count"), frauds=("y", "sum"))
    t["fraud_rate"] = t["frauds"] / t["labelled"].replace(0, np.nan)
    return t


def describe_partition(comp, is_fraud: pd.Series, ref=None) -> dict:
    """Headline numbers for one component partition.

    Size, measured over *transactions* (not over components, which would be dominated by the
    many size-1 components):
      largest_share: share of transactions in the biggest component
      tx_alone:      share of transactions alone in their component (no link survived)
      typical_size:  size of the component an average transaction sits in
                     (transaction-weighted mean = sum(size^2) / n_tx)

    Fraud grouping, only over components with >= 2 labelled (train) transactions, because a
    lone transaction is trivially "pure":
      purity:        share of those components whose labels are all the same
      purity_chance: the purity expected if labels were random, given each component's
                     number of labelled transactions: mean(p^n + (1-p)^n), p = fraud rate.
                     A pair is all-same ~93% of the time by chance, so compare against this.
      purity_lift:   purity - purity_chance (≈0 means the grouping carries no fraud signal)
      fraud_grouped: share of all train frauds that sit in a component with >= 2 labelled
                     transactions and fraud rate > 50% (fraud grouped with other fraud)

    vs ref (e.g. uid), on rows where ref is known:
      homogeneity  = each component contains one uid only  (1 = never merges uids)
      completeness = each uid sits in one component        (1 = never splits a uid)
      ARI          = pair-level agreement (1 = identical, ~0 = no better than chance)
    Many singleton components push homogeneity up (a singleton never mixes uids), so read
    it together with tx_alone.
    """
    t = component_table(comp, is_fraud)
    n_tx = t["size"].sum()
    multi = t[t["labelled"] >= 2]
    p = t["frauds"].sum() / t["labelled"].sum()
    n = multi["labelled"].to_numpy(dtype=float)
    purity = ((multi["fraud_rate"] == 0) | (multi["fraud_rate"] == 1)).mean()
    purity_chance = np.mean(p ** n + (1 - p) ** n) if len(n) else np.nan
    out = {
        "components": len(t),
        "largest_share": t["size"].max() / n_tx,
        "tx_alone": t.loc[t["size"] == 1, "size"].sum() / n_tx,
        "typical_size": (t["size"].astype(float) ** 2).sum() / n_tx,
        "purity": purity,
        "purity_chance": purity_chance,
        "purity_lift": purity - purity_chance,
        "fraud_grouped": multi.loc[multi["fraud_rate"] > 0.5, "frauds"].sum() / t["frauds"].sum(),
    }
    if ref is not None:
        known = ref.notna().to_numpy()
        r, _ = pd.factorize(ref[known])
        c = np.asarray(comp)[known]
        out["homogeneity"] = metrics.homogeneity_score(r, c)
        out["completeness"] = metrics.completeness_score(r, c)
        out["ARI_vs_ref"] = metrics.adjusted_rand_score(r, c)
    return out


# ---------------------------------------------------------------- save / load
def save_graph(tx, edges, entities, out_dir: Path = PROCESSED):
    """Cache the graph for steps 3 and 4 (data/processed/graph_*.parquet)."""
    tx[["TransactionID", "TransactionDT", "day", "is_test", "isFraud"]].to_parquet(
        out_dir / "graph_tx.parquet", index=False)
    edges.to_parquet(out_dir / "graph_edges.parquet", index=False)
    entities.to_parquet(out_dir / "graph_entities.parquet", index=False)


def load_graph(out_dir: Path = PROCESSED):
    return (pd.read_parquet(out_dir / "graph_tx.parquet"),
            pd.read_parquet(out_dir / "graph_edges.parquet"),
            pd.read_parquet(out_dir / "graph_entities.parquet"))
