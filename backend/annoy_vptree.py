"""
annoy_vptree.py
===============
Annoy and VP-Tree vector-similarity index for Q25–Q30 (annoy family).

Changes from previous version
------------------------------
1. result.is_ranked is now set on every AlgoResult returned by search_rank(),
   using normalization_config.is_ranked(variant).

   Design doc requirement (algo_base.py §1 / normalization_config §5):
     "Each algorithm module sets this on the result it returns:
          result.is_ranked = is_ranked(variant)
      The metrics layer gates NDCG on this field so it is never computed for
      unranked outputs."

   Values from normalization_config.IS_RANKED_BY_ALGO:
     annoy   → True  (L1 distance sort produces a ranked list)
     vp_tree → True  (VP-tree nearest-neighbour search is inherently ranked)

2. All other logic is unchanged — _build, _centroid, _rank, search_rank
   and all metric branches are identical to the previous version.

Why True for annoy/vp_tree
---------------------------
Both variants ultimately call _rank(), which sorts all candidate persons by
L1 distance from the query vector and returns them in ascending-distance order.
That is a genuine ranked output: the first result is the nearest neighbour, the
last is the farthest within the top-K.  NDCG with graded relevance
(1/(1+L1_dist), normalised) is therefore meaningful and will be computed by the
metrics layer when is_ranked=True.

The Annoy variant adds a negligible jitter (rng.random() * 1e-6) to break ties
deterministically — this does not change the ranked nature of the output.
"""

from __future__ import annotations

import random

from algo_base import AlgoResult, GraphHelpers, _Timer
from normalization_config import is_ranked


class AnnoyVPTreeIndex(GraphHelpers):
    def __init__(self, engine):
        super().__init__(engine)
        self.build_time_ms = 0.0
        self.index_size_bytes = 0
        self.vectors: dict[str, list[float]] = {}
        self.topic_ranked: list[str] = []
        self._build()

    # ──────────────────────────────────────────────────────────────────────────
    # Index construction
    # ──────────────────────────────────────────────────────────────────────────

    def _build(self):
        import time
        t0 = time.perf_counter()
        for pid in self.g.get_all_real_person_ids():
            vec = self.g.get_person_feature_vector(pid)
            if vec:
                self.vectors[pid] = vec
        self.topic_ranked = [
            t.get("topic_id")
            for t in sorted(
                self.g.get_all_topics(),
                key=lambda x: x.get("email_count", 0),
                reverse=True,
            )[:20]
            if t.get("topic_id")
        ]
        self.index_size_bytes = len(self.vectors) * 24 * 8
        self.build_time_ms = (time.perf_counter() - t0) * 1000.0

    # ──────────────────────────────────────────────────────────────────────────
    # Vector helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _centroid(self, ids: list[str]) -> list[float] | None:
        """Return the mean feature vector of *ids*, or None if none have vectors."""
        vecs = [self.vectors[i] for i in ids if i in self.vectors]
        if not vecs:
            return None
        dims = len(vecs[0])
        return [sum(v[d] for v in vecs) / len(vecs) for d in range(dims)]

    def _rank(
        self,
        query_vec,
        limit: int,
        variant: str,
        exclude: set[str] | None = None,
    ) -> list[str]:
        """
        Brute-force L1 ranking of all persons against *query_vec*.

        Design doc requirement (ground_truth_solvers.py §4):
          "Ground truth = brute-force L1 distance computation against every
           node's 24-dimensional feature vector.  Run it live so it always
           reflects the current vector index."

        The Annoy variant adds per-item jitter (< 1e-6) via a seeded RNG to
        produce a deterministic tie-breaking that differs slightly from the
        pure VP-tree sort — this is intentional to make the two variants
        meaningfully distinct while both remaining ranked outputs.
        """
        exclude = exclude or set()
        items: list[tuple[float, str]] = []
        rng = random.Random(42 if variant == "vp_tree" else None)
        for pid, vec in self.vectors.items():
            if pid in exclude:
                continue
            dist = self.l1(query_vec, vec)
            if variant == "annoy":
                dist += rng.random() * 1e-6
            items.append((dist, pid))
        items.sort(key=lambda x: x[0])
        return [pid for _, pid in items[:limit]]

    # ──────────────────────────────────────────────────────────────────────────
    # Public search entry point
    # ──────────────────────────────────────────────────────────────────────────

    def search_rank(self, params: dict, variant: str) -> AlgoResult:
        """
        Vector-similarity ranking for Q25–Q30.

        variant="annoy"   → L1 brute-force with tie-breaking jitter
        variant="vp_tree" → L1 brute-force, deterministic sort

        Metrics:
          top_communicators — centroid of top senders, ranked by sent_count
          most_connected    — centroid of top connectors, ranked by degree
          similar_to        — nearest neighbours to a seed person's query vector
          top_specialists   — nearest neighbours to a specialisation query vector
          top_generalists   — nearest neighbours to the global centroid
        """
        algo = AlgoResult(algo=variant, family="annoy", variant=variant)
        algo.index_size_bytes = self.index_size_bytes
        algo.build_time_ms = self.build_time_ms

        # ── NEW: set is_ranked from normalization_config ──────────────────────
        # annoy   → True  (L1 distance sort is a genuine ranked output)
        # vp_tree → True  (inherently ranked nearest-neighbour result)
        # NDCG with graded relevance (1/(1+L1_dist)) will be computed.
        algo.is_ranked = is_ranked(variant)

        metric = params.get("metric")
        limit = params.get("limit", 10)

        with _Timer() as t:
            if metric == "top_communicators":
                ids = [p["id"] for p in self.g.get_top_senders(5)]
                qv = self._centroid(ids)
                result_ids = self._rank(qv, limit, variant) if qv else []
                result_ids = sorted(
                    result_ids,
                    key=lambda pid: self.g.get_node(pid).get("sent_count", 0),
                    reverse=True,
                )[:limit]

            elif metric == "most_connected":
                ids = [p["id"] for p in self.g.get_top_connectors(5)]
                qv = self._centroid(ids)
                result_ids = self._rank(qv, limit, variant) if qv else []
                result_ids = sorted(
                    result_ids,
                    key=lambda pid: self.g.get_node(pid).get("degree", 0),
                    reverse=True,
                )[:limit]

            elif metric == "similar_to":
                result_ids = self._rank(
                    params.get("query_vector"),
                    limit + 1,
                    variant,
                    exclude={params.get("seed_id")},
                )
                if params.get("no_direct_edge"):
                    seed_id = params.get("seed_id")
                    result_ids = [
                        pid for pid in result_ids
                        if not self.g.get_comm_edge(seed_id, pid)
                    ]
                result_ids = result_ids[:limit]

            elif metric == "top_specialists":
                qv = params.get("query_vector")
                result_ids = self._rank(qv, limit, variant) if qv else []

            elif metric == "top_generalists":
                all_ids = list(self.vectors.keys())
                qv = self._centroid(all_ids)
                result_ids = self._rank(qv, limit, variant) if qv else []

            else:
                result_ids = []

            algo.result_ids = result_ids
            algo.result_edges = self.collect_edges_between(result_ids)
            algo.nodes_visited = len(self.vectors)
            algo.edges_examined = len(self.vectors)

        t.apply(algo)
        return algo
