"""
normalization_config.py
=======================
Single source of truth for every "lock before coding" evaluation decision.

Design-doc mandate
------------------
All normalization constants must live here rather than being scattered as
magic numbers.  Any module that previously hardcoded ``extra.get("k", 10)``
or ``k = 10`` must import from this file instead.

Current consumers
-----------------
- evaluation_metrics.py   — FAMILY_K, MIN_SPEARMAN_N, _DENSE_DIM_SLICE,
                             _SPARSE_DIM_SLICE (already imports from here)
- algo_comparison.py      — FAMILY_K, STABILITY_RUNS, MIN_SPEARMAN_N
- ground_truth_solvers.py — FAMILY_K, ALL_PATHS_MAX_DEPTH, MIN_SPEARMAN_N
- query_dispatcher.py     — ALL_PATHS_MAX_DEPTH (for cap enforcement on Q14)
- hnsw_nsg.py             — IS_RANKED_BY_ALGO  (set result.is_ranked)
- scann_ivf.py            — IS_RANKED_BY_ALGO
- lsh_simhash.py          — IS_RANKED_BY_ALGO
- annoy_vptree.py         — IS_RANKED_BY_ALGO

Immutability contract
---------------------
These constants are frozen at process startup.  Do not import this module
and then mutate its members at runtime — any per-query variation belongs in
the query params dict, not here.

Every constant below has an associated rationale comment that documents *why*
the value was chosen.  If you change a value, update its rationale comment.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final


# ═══════════════════════════════════════════════════════════════════════════════
# 1. K PER FAMILY
#    "K must be fixed per query family, not per query."  — design doc §3
# ═══════════════════════════════════════════════════════════════════════════════

# K for each algorithm family.
#
# Rationale per family:
#   hnsw  (Q1–Q10, neighbor traversal)  — K=10: neighbor queries are
#     inherently local; the 10 closest contacts cover the meaningful
#     egocentric graph for the Enron dataset.
#
#   scann (Q11–Q18, path queries)        — K=5: path queries return nodes on
#     a single path between two endpoints, not a ranked recall set.  Shorter
#     K prevents inflate recall numbers on long paths that happen to share
#     many intermediate nodes with the ground truth.
#
#   lsh   (Q19–Q24, content queries)    — K=20: recall matters more than
#     precision for keyword search; a higher K ensures that semantically
#     relevant emails ranked 11–20 by exact TF-IDF are not silently excluded
#     from the recall computation.  Using K=10 here would produce
#     artificially low and misleading recall numbers.
#
#   annoy (Q25–Q30, vector similarity)  — K=10: 24-dim L1 ranking queries
#     return the most similar persons; K=10 is standard for nearest-neighbour
#     retrieval benchmarks and matches the HNSW family for comparability.
#
# Note: index family (Q31–Q40) has no K because ground truth is the schema,
# not a result set.  Precision@K is not computed for index queries.

FAMILY_K: Final[dict[str, int]] = MappingProxyType({   # type: ignore[assignment]
    "hnsw":  10,   # Q1–Q10  neighbor traversal
    "scann":  5,   # Q11–Q18 path queries
    "lsh":   20,   # Q19–Q24 content queries
    "annoy": 10,   # Q25–Q30 vector similarity
})

# Convenience accessor — returns FAMILY_K[family] or the given default.
def get_k(family: str, default: int = 10) -> int:
    """
    Return the canonical K for *family*, or *default* if the family is not in
    FAMILY_K (e.g. "index").

    Usage
    -----
    Instead of: ``k = extra.get("k", 10)``
    Use:        ``k = get_k(family)``
    """
    return FAMILY_K.get(family, default)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. FEWER-THAN-K HANDLING (K clipping)
#    "When the GT set has fewer than K members, clip K to the actual GT size."
#    — design doc §3
# ═══════════════════════════════════════════════════════════════════════════════

# When the ground truth set for a specific query has fewer than FAMILY_K[family]
# members, K is clipped to the actual GT size.  The clip event must be logged
# by GroundTruthRegistry.
#
# Rationale: A node with only 3 true neighbors when K=10 should produce
# Recall@3, not Recall@10.  Padding with non-neighbors would inflate the
# denominator and make recall artificially low.
#
# The CLIP_RATE_WARN_THRESHOLD below triggers a warning log when more than
# this fraction of queries within a family require clipping.  If 30%+ of
# queries get clipped, the K choice for that family is wrong for the dataset.

CLIP_RATE_WARN_THRESHOLD: Final[float] = 0.30   # warn if >30% of queries clip K


# ═══════════════════════════════════════════════════════════════════════════════
# 3. PATH QUERY DEPTH CAPS  (Q11–Q18, ScaNN family)
#    "The depth cap must be the same cap you give the algorithms."
#    — design doc §1
# ═══════════════════════════════════════════════════════════════════════════════

# Maximum search depth for SHORTEST_PATH queries (Q11–Q13, Q15–Q18).
#
# Rationale: BFS/Dijkstra on a 150K-node graph is bounded by this depth to
# keep ground-truth computation tractable.  The algorithms receive the same
# cap, so path stretch is always computed against a comparably limited GT.
SHORTEST_PATH_MAX_DEPTH: Final[int] = 8

# Maximum search depth for ALL_PATHS queries (Q14).
#
# Rationale: Full DFS enumeration of all simple paths is exponential in the
# depth limit.  Depth 4 is tractable on the Enron subgraph; depth 5 is
# acceptable on small components.  The design doc explicitly warns:
# "If you let the algorithms go to depth 6 but only enumerate GT to depth 4,
# your path completeness metric is meaningless."
#
# This constant must be passed identically to:
#   1. GroundTruthRegistry (dfs_all_paths_gt)
#   2. query_dispatcher._q_all_paths()
ALL_PATHS_MAX_DEPTH: Final[int] = 4


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MULTIPLE SHORTEST PATHS
#    "Any optimal path = stretch 1.0."  — design doc §3
# ═══════════════════════════════════════════════════════════════════════════════

# When multiple paths of equal length exist between two nodes, path stretch
# is 1.0 if the algorithm returns ANY one of them.  Only stretch > 1.0 is
# penalised.
#
# For Q14 (ALL_PATHS), path completeness = fraction of distinct optimal paths
# returned.  Finding 3 of 5 equally-short paths → 0.6 completeness.
# This constant is not a tunable — it is a documentation anchor.
MULTIPLE_OPTIMAL_PATHS_STRETCH: Final[float] = 1.0   # any optimal path is perfect


# ═══════════════════════════════════════════════════════════════════════════════
# 5. RANKED VS UNRANKED ALGORITHM METADATA
#    "No NDCG for unranked outputs — record in algo metadata." — design doc §3
# ═══════════════════════════════════════════════════════════════════════════════

# Per-algorithm ranked/unranked flag.
#
# Rationale: NDCG requires a ranked output.  When an algorithm returns an
# unranked set, NDCG must not be computed — computing it would require
# imputing a ranking, which contaminates the metric.
#
# Each algorithm in the four families must set ``result.is_ranked`` to the
# value in this dict when building its AlgoResult.
#
# Current assignments:
#   hnsw      — True:  results are ordered by edge weight descending
#                      (see HNSWNSGIndex._order_neighbors_by_weight)
#   nsg       — True:  NSG greedy descent produces a ranked traversal order
#   scann     — True:  BFS from topic-cluster start produces path order
#   ivf_flat  — True:  IVF probe returns path in traversal order
#   lsh       — False: band-hash union returns an unordered candidate set;
#                      the post-hoc score sort gives a *proxy* ranking but
#                      the design doc requires we not impute a ranking for
#                      an inherently unranked structure.  Mark False so NDCG
#                      is skipped.
#   simhash   — False: hamming-neighbour union is unordered; same reasoning.
#   annoy     — True:  L1 distance sort produces a ranked list
#   vp_tree   — True:  VP-tree nearest-neighbour search is inherently ranked

IS_RANKED_BY_ALGO: Final[dict[str, bool]] = MappingProxyType({  # type: ignore[assignment]
    "hnsw":     True,
    "nsg":      True,
    "scann":    True,
    "ivf_flat": True,
    "lsh":      False,   # unranked set — NDCG must be skipped
    "simhash":  False,   # unranked set — NDCG must be skipped
    "annoy":    True,
    "vp_tree":  True,
})

# Families for which Kendall τ is meaningful.
# Partial Kendall τ is only computed when the family appears here AND
# the algorithm's IS_RANKED_BY_ALGO entry is True.
RANKED_FAMILIES: Final[frozenset[str]] = frozenset({"hnsw", "annoy"})


def is_ranked(algo: str) -> bool:
    """
    Return True if *algo* produces a ranked output.

    Usage in algorithm modules
    --------------------------
        from normalization_config import is_ranked
        result.is_ranked = is_ranked(variant)   # variant = "hnsw"/"lsh"/etc.

    Usage in metrics/comparison
    ---------------------------
        if not is_ranked(result.algo):
            # skip NDCG — cannot impute a ranking
            ...
    """
    return IS_RANKED_BY_ALGO.get(algo, False)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. NDCG GRADED RELEVANCE (vector similarity queries, Q25–Q30)
#    "Relevance must be graded, not binary." — design doc §3
# ═══════════════════════════════════════════════════════════════════════════════

# Families that require graded (smooth) relevance for NDCG.
# For all other families, binary relevance (1/(1+rank)) is used.
#
# Graded relevance formula (Annoy family):
#   relevance(pid) = 1 / (1 + L1_distance(pid, query_vector))
#   Normalised so that the closest neighbour has relevance = 1.0.
#
# Rationale: binary relevance collapses NDCG toward Precision@K for vector
# queries, because the binary 0/1 signal loses the smooth distance gradient
# that separates a near-miss (L1=0.01) from a true outlier (L1=5.0).
GRADED_RELEVANCE_FAMILIES: Final[frozenset[str]] = frozenset({"annoy"})


# ═══════════════════════════════════════════════════════════════════════════════
# 7. SPEARMAN ρ MINIMUM SAMPLE SIZE
#    "Skip Spearman on buckets with < 10 pairs." — design doc §3
# ═══════════════════════════════════════════════════════════════════════════════

# Minimum number of ranked pairs required before Spearman ρ is computed.
# Below this threshold, the correlation coefficient is statistically
# meaningless — do not compute it, and flag the result in output.
#
# Rationale: On 3-item buckets, Spearman ρ has only 6 possible values and
# a standard error of ≈ 0.77.  The design doc is explicit: "Do not compute
# Spearman on 3-item buckets — the number will be meaningless and will
# pollute your aggregate correlation score."
MIN_SPEARMAN_N: Final[int] = 10


# ═══════════════════════════════════════════════════════════════════════════════
# 8. TREE EDIT DISTANCE CONFIG  (thread reconstruction, Q36 / Q40)
#    "Tree edit distance normalized by tree size." — design doc §3
# ═══════════════════════════════════════════════════════════════════════════════

# Maximum tree depth at which the recursive TED approximation in
# _compute_thread_reconstruction_accuracy() is considered reliable.
# Above this depth, replace the recursive skeleton with a full Zhang-Shasha
# implementation.
#
# Rationale: The current recursive approximation aligns children greedily by
# position (not by optimal matching).  For shallow email thread trees (typical
# depth 2–5 in the Enron corpus) this is accurate enough.  Above depth 10,
# the greedy alignment can diverge significantly from the true TED.
TED_MAX_RELIABLE_DEPTH: Final[int] = 10

# Cost model used by the TED approximation.
# Values are conceptual documentation — the actual costs are hardcoded in
# _compute_thread_reconstruction_accuracy() and must match these if changed.
TED_INSERT_COST: Final[int] = 1    # insert a node absent from reconstructed tree
TED_DELETE_COST: Final[int] = 1    # delete a node absent from ground truth tree
TED_RELABEL_COST: Final[int] = 1   # node IDs differ at the same tree position

# Thread accuracy is expressed as: 1.0 - (TED / max(size_a, size_b)).
# A linear chain returned when GT has 3 branches is structurally wrong in a
# way that set overlap (Jaccard) would not catch — this metric catches it.


# ═══════════════════════════════════════════════════════════════════════════════
# 9. STABILITY RUNS
#    "stddev across 10 repeated identical queries" — design doc §2
# ═══════════════════════════════════════════════════════════════════════════════

# Number of repeated identical queries required before stability metrics
# (stddev of recall and NDCG) are considered meaningful.
#
# Rationale: 10 is the minimum for a reliable standard deviation estimate.
# Fewer samples produce high-variance stddev estimates that are misleading.
# The design doc explicitly uses 10 as the window size.
STABILITY_RUNS: Final[int] = 10


# ═══════════════════════════════════════════════════════════════════════════════
# 10. FEATURE VECTOR DIMENSION SPLIT  (Annoy family, Q25–Q30)
#     "Split NDCG by dense dims (1–4) vs sparse dims (5–24)." — design doc §2
# ═══════════════════════════════════════════════════════════════════════════════

# The 24-dimensional person feature vector is partitioned into:
#   Dense  dims: indices 0–3   (1-based: dims 1–4)
#   Sparse dims: indices 4–23  (1-based: dims 5–24)
#
# Rationale: Dense dimensions encode high-signal features (sent_count, degree,
# dept_centrality, topic_breadth) that dominate L1 distance in the Enron
# vectors.  Sparse dimensions encode fine-grained keyword co-occurrence
# weights that are individually small but collectively informative.
# Measuring NDCG independently on each partition reveals whether the algorithm
# is over-fitting to the dense signal and ignoring the sparse signal.
FEATURE_VECTOR_DIMS: Final[int] = 24
DENSE_DIM_SLICE: Final[slice] = slice(0, 4)     # indices 0–3 (dims 1–4)
SPARSE_DIM_SLICE: Final[slice] = slice(4, 24)   # indices 4–23 (dims 5–24)


# ═══════════════════════════════════════════════════════════════════════════════
# 11. GROUND TRUTH TIMING POLICY
#     "Live at query time, same graph state." — design doc §1
# ═══════════════════════════════════════════════════════════════════════════════

# This is not a numeric constant — it is a named policy flag that documents
# the architectural decision.  Modules that call GroundTruthRegistry.solve()
# can assert against this flag in tests to verify that GT is not being loaded
# from a static file.
#
# Value: True  = GT is always computed live at query time on the current graph.
#        False = GT is loaded from a precomputed file (NOT PERMITTED).
GROUND_TRUTH_IS_LIVE: Final[bool] = True


# ═══════════════════════════════════════════════════════════════════════════════
# 12. INDEX FAMILY (Q31–Q40) — no K, qualitative only
# ═══════════════════════════════════════════════════════════════════════════════

# Query IDs that belong to the index family.  These queries have no
# numeric K and no recall@K metric — correctness is checked against the
# schema, not a ground truth result set.
#
# Precision@K is flagged as "qualitative-only" for these queries.
# Human evaluation is a one-time calibration step, not a per-query metric.
INDEX_QUERY_IDS: Final[frozenset[int]] = frozenset(range(31, 41))   # Q31–Q40

# Query ID ranges per family — useful for dispatchers and validators.
FAMILY_QUERY_RANGES: Final[dict[str, range]] = MappingProxyType({   # type: ignore[assignment]
    "hnsw":  range(1, 11),    # Q1–Q10
    "scann": range(11, 19),   # Q11–Q18
    "lsh":   range(19, 25),   # Q19–Q24
    "annoy": range(25, 31),   # Q25–Q30
    "index": range(31, 41),   # Q31–Q40
})


def family_for_query_id(query_id: int) -> str | None:
    """
    Return the algorithm family name for *query_id*, or None if out of range.

    Usage
    -----
        family = family_for_query_id(14)   # → "scann"
        family = family_for_query_id(99)   # → None
    """
    for family, r in FAMILY_QUERY_RANGES.items():
        if query_id in r:
            return family
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# 13. PAYLOAD SIZE ESTIMATION
# ═══════════════════════════════════════════════════════════════════════════════

# Byte cost estimates used by SearchAlgorithmRunner._payload_bytes().
# These are rough estimates suitable for the query_trace.payload_bytes field.
# When exact serialisation size is required, compute it directly.
PAYLOAD_BYTES_PER_NODE: Final[int] = 120   # estimated serialized bytes per node
PAYLOAD_BYTES_PER_EDGE: Final[int] = 80    # estimated serialized bytes per edge


# ═══════════════════════════════════════════════════════════════════════════════
# 14. SUMMARY TABLE  (reference only — not parsed at runtime)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Decision                  Value                   Constant
# ─────────────────────────────────────────────────────────────────────────────
# K per family              neighbors:10, paths:5,  FAMILY_K
#                           content:20, vectors:10
# Fewer-than-K handling     clip K to GT size,      CLIP_RATE_WARN_THRESHOLD
#                           warn if >30% clipped
# Multiple shortest paths   any optimal = 1.0       MULTIPLE_OPTIMAL_PATHS_STRETCH
# ALL_PATHS depth cap       4                       ALL_PATHS_MAX_DEPTH
# SHORTEST_PATH depth cap   8                       SHORTEST_PATH_MAX_DEPTH
# Ranked vs unranked        no NDCG for unranked    IS_RANKED_BY_ALGO
# NDCG graded relevance     1/(1+L1), normalised    GRADED_RELEVANCE_FAMILIES
# Spearman minimum n        10 pairs                MIN_SPEARMAN_N
# Thread correctness        tree edit distance      TED_MAX_RELIABLE_DEPTH
# Stability window          10 runs                 STABILITY_RUNS
# Dim split (annoy)         dense:0-3, sparse:4-23  DENSE_DIM_SLICE / SPARSE_DIM_SLICE
# Ground truth timing       live at query time      GROUND_TRUTH_IS_LIVE
# Index queries (Q31-40)    qualitative only        INDEX_QUERY_IDS
# ─────────────────────────────────────────────────────────────────────────────
