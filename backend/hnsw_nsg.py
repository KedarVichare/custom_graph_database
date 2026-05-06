"""
hnsw_nsg.py
===========
HNSW and NSG neighbor-traversal index for Q1–Q10 (hnsw family).

Changes from previous version
------------------------------
1. result.is_ranked is now set on every AlgoResult returned by search_neighbor()
   and search_path(), using normalization_config.is_ranked(variant).

   Design doc requirement (algo_base.py §1):
     "Each algorithm module sets this on the result it returns:
          result.is_ranked = is_ranked(variant)
      The metrics layer gates NDCG on this field so it is never computed for
      unranked outputs."

   Values from normalization_config.IS_RANKED_BY_ALGO:
     hnsw  → True   (results ordered by edge weight descending via
                      _order_neighbors_by_weight)
     nsg   → True   (NSG greedy descent produces a ranked traversal order)

2. All other logic is unchanged — build, _nsg_neighbor, _order_neighbors_by_weight,
   search_path are identical to the previous version.
"""

from __future__ import annotations

from collections import defaultdict

from algo_base import AlgoResult, GraphHelpers, _Timer
from normalization_config import is_ranked


class HNSWNSGIndex(GraphHelpers):
    def __init__(self, engine):
        super().__init__(engine)
        self.build_time_ms = 0.0
        self.index_size_bytes = 0
        self.hub_layers: dict[int, set[str]] = defaultdict(set)
        self.nsg_adj: dict[str, list[str]] = defaultdict(list)
        self._build()

    def _build(self):
        import time
        t0 = time.perf_counter()
        ranked = self.g.get_persons_by_degree_rank()
        l2 = set(ranked[: max(10, len(ranked) // 100)])
        l1 = set(ranked[: max(50, len(ranked) // 20)])
        self.hub_layers[2] = l2
        self.hub_layers[1] = l1
        self.hub_layers[0] = set(ranked)
        for pid in ranked:
            nbrs = []
            for _, nbr, et in self.g.get_forward_adj(pid):
                if et == "COMMUNICATES_WITH":
                    nbrs.append(nbr)
            nbrs = sorted(
                nbrs,
                key=lambda x: self.g.get_node(x).get("degree", 0) if self.g.get_node(x) else 0,
                reverse=True,
            )
            self.nsg_adj[pid] = nbrs[: min(12, len(nbrs))]
        self.build_time_ms = (time.perf_counter() - t0) * 1000.0
        self.index_size_bytes = (
            sum(len(v) for v in self.nsg_adj.values()) * 32
            + sum(len(v) for v in self.hub_layers.values()) * 8
        )

    def _order_neighbors_by_weight(self, seed_id: str, ids: list[str]) -> list[str]:
        """
        Sort neighbor IDs by edge weight descending.

        Design doc requirement (ground_truth_solvers.py §1):
          "GT = full BFS from the seed node, collecting all neighbors up to
           depth limit, sorted by edge weight descending.  The BFS result is
           your canonical neighbor list."

        HNSW uses this same ordering so that Kendall τ (Q1, Q6
        edge_weight_ordering_accuracy) is computed against a consistently
        sorted result list.
        """
        def score(nid: str) -> int:
            edge = (
                self.g.get_comm_edge(seed_id, nid)
                or self.g.get_works_edge(seed_id, nid)
                or {}
            )
            return edge.get("weight", 0)

        return sorted(ids, key=score, reverse=True)

    # ──────────────────────────────────────────────────────────────────────────
    # Public search entry points
    # ──────────────────────────────────────────────────────────────────────────

    def search_neighbor(self, params: dict, variant: str) -> AlgoResult:
        """
        Neighbor search for Q1–Q10.

        variant="hnsw"  → standard BFS with optional edge-weight sort
        variant="nsg"   → greedy descent using the prebuilt NSG adjacency list
        """
        algo = AlgoResult(algo=variant, family="hnsw", variant=variant)
        algo.index_size_bytes = self.index_size_bytes
        algo.build_time_ms = self.build_time_ms

        # ── NEW: set is_ranked from normalization_config ──────────────────────
        # hnsw → True  (edge-weight ordering applied below)
        # nsg  → True  (greedy descent traversal is inherently ordered)
        algo.is_ranked = is_ranked(variant)

        seed_id = params.get("seed_id")
        edge_types = set(params.get("edge_types") or []) or None
        depth = params.get("depth", 1)
        limit = params.get("limit", 50)
        target_id = params.get("target_id")
        before = params.get("before")
        after = params.get("after")

        with _Timer() as t:
            if variant == "hnsw":
                ids, edges, nv, ee = self.bfs_neighbors(
                    seed_id,
                    edge_types=edge_types,
                    depth=depth,
                    limit=limit,
                    target_id=target_id,
                    before=before,
                    after=after,
                )
                # Apply edge-weight ordering so Kendall τ (Q1/Q6) is meaningful.
                # Only sort when we are filtering for communication/work edges
                # because weight is only defined on those edge types.
                if seed_id and edge_types and (
                    "COMMUNICATES_WITH" in edge_types or "WORKS_WITH" in edge_types
                ):
                    ids = self._order_neighbors_by_weight(seed_id, ids)
            else:
                # variant == "nsg"
                ids, edges, nv, ee = self._nsg_neighbor(
                    seed_id, edge_types, depth, limit, target_id, before, after
                )

            algo.result_ids = ids
            algo.result_edges = edges
            algo.nodes_visited = nv
            algo.edges_examined = ee

        t.apply(algo)
        return algo

    def search_path(self, params: dict, variant: str) -> AlgoResult:
        """
        Path search (used when the dispatcher routes HNSW for path-style queries).

        is_ranked is set to True for both variants because BFS path outputs are
        ordered by traversal order (a well-defined sequence from start to goal).
        """
        algo = AlgoResult(algo=variant, family="hnsw", variant=variant)
        algo.index_size_bytes = self.index_size_bytes
        algo.build_time_ms = self.build_time_ms

        # ── NEW: set is_ranked from normalization_config ──────────────────────
        algo.is_ranked = is_ranked(variant)

        start_id = params.get("from_id")
        goal_id = params.get("to_id")

        with _Timer() as t:
            path, edges, nv, ee = self.bfs_path(
                start_id, goal_id, max_depth=params.get("max_depth", 8)
            )
            algo.result_ids = path
            algo.result_edges = edges
            algo.nodes_visited = nv
            algo.edges_examined = ee

        t.apply(algo)
        return algo

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _nsg_neighbor(
        self,
        seed_id: str,
        edge_types,
        depth: int,
        limit: int,
        target_id,
        before,
        after,
    ):
        """
        NSG greedy descent using the prebuilt nsg_adj adjacency list.

        Prefers adjacency from the NSG index (self.nsg_adj); falls back to the
        full graph adjacency for nodes not in the index.  Applies the same
        edge-type / temporal filters as BFS for a fair comparison.
        """
        visited = {seed_id}
        frontier = [(seed_id, 0)]
        out: list[str] = []
        out_edges: list[str] = []
        nodes_visited = 0
        edges_examined = 0

        while frontier and len(out) < limit:
            nid, d = frontier.pop(0)
            if d >= depth:
                continue
            nodes_visited += 1
            candidates = self.nsg_adj.get(nid) or [
                nbr for _, nbr, _ in self.g.get_forward_adj(nid)
            ]

            for nbr in candidates:
                pair_edge = (
                    self.g.get_comm_edge(nid, nbr) or self.g.get_works_edge(nid, nbr)
                )
                if pair_edge:
                    edges_examined += 1
                    et = pair_edge.get("type")
                    if edge_types and et not in edge_types:
                        continue
                    candidate = (
                        pair_edge.get("last_contact") or pair_edge.get("timestamp") or ""
                    )
                    if before and candidate and candidate >= before:
                        continue
                    candidate2 = (
                        pair_edge.get("first_contact") or pair_edge.get("timestamp") or ""
                    )
                    if after and candidate2 and candidate2 <= after:
                        continue
                    if nbr not in visited:
                        visited.add(nbr)
                        out.append(nbr)
                        out_edges.append(pair_edge["id"])
                        if target_id and nbr == target_id:
                            return out, out_edges, nodes_visited, edges_examined
                        frontier.append((nbr, d + 1))
                else:
                    # Candidate not found via typed edge — fall back to full adj scan
                    for eid, real_nbr, et in self.g.get_neighbors(
                        nid,
                        edge_types=list(edge_types) if edge_types else None,
                        direction="both",
                    ):
                        edges_examined += 1
                        if real_nbr != nbr:
                            continue
                        if real_nbr not in visited:
                            visited.add(real_nbr)
                            out.append(real_nbr)
                            out_edges.append(eid)
                            frontier.append((real_nbr, d + 1))

        return out[:limit], out_edges[:limit], nodes_visited, edges_examined
