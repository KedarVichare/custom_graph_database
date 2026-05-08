"""
scann_ivf.py
============
ScaNN and IVF-Flat path-search index for Q11–Q18 (scann family).

Changes from previous version
------------------------------
1. result.is_ranked is now set on every AlgoResult returned by search_path()
   and search_neighbor(), using normalization_config.is_ranked(variant).

   Design doc requirement (algo_base.py §1 / normalization_config §5):
     "Each algorithm module sets this on the result it returns:
          result.is_ranked = is_ranked(variant)
      The metrics layer gates NDCG on this field so it is never computed for
      unranked outputs."

   Values from normalization_config.IS_RANKED_BY_ALGO:
     scann    → True  (BFS from a topic-cluster start produces an ordered path)
     ivf_flat → True  (IVF probe returns path nodes in BFS traversal order)

2. All other logic is unchanged — _build, _shared_topics, _bridge_route,
   _ivf_route, _clustered_neighbor, search_path, search_neighbor are identical
   to the previous version.

Why True for scann/ivf_flat
----------------------------
Both variants return a sequence of node IDs representing a path through the
graph (or an ordered BFS frontier for neighbor queries).  Path nodes are
inherently ordered — the first element is the start node, the last is the
goal.  BFS traversal order is a well-defined ranked sequence from source to
destination.  NDCG is therefore meaningful here, using binary relevance
(1/(1+rank)) since the scann family does not use vector distances.

The metrics layer already gates NDCG on result.is_ranked before calling
ndcg_at_k() — setting True here enables that path for both scann variants.
"""

from __future__ import annotations

from collections import defaultdict

from algo_base import AlgoResult, GraphHelpers, _Timer
from normalization_config import is_ranked


class ScaNNIVFIndex(GraphHelpers):
    def __init__(self, engine):
        super().__init__(engine)
        self.build_time_ms = 0.0
        self.index_size_bytes = 0
        self.person_clusters: dict[str, set[str]] = defaultdict(set)
        self.topic_clusters: dict[str, set[str]] = defaultdict(set)
        self.bridge_nodes: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._build()

    PATH_EDGE_TYPES = {"COMMUNICATES_WITH"}

    # ──────────────────────────────────────────────────────────────────────────
    # Index construction
    # ──────────────────────────────────────────────────────────────────────────

    def _build(self):
        import time
        t0 = time.perf_counter()
        for pid in self.g.get_all_real_person_ids():
            for topic_node_id, edge in self.g.get_topics_for_person(pid):
                tid = edge.get("topic_id")
                if tid:
                    self.person_clusters[pid].add(tid)
                    self.topic_clusters[tid].add(pid)
        pids = list(self.person_clusters.keys())
        for pid in pids:
            topics = sorted(self.person_clusters[pid])
            for i in range(len(topics)):
                for j in range(i + 1, len(topics)):
                    self.bridge_nodes[(topics[i], topics[j])].add(pid)
        self.index_size_bytes = (
            sum(len(v) for v in self.topic_clusters.values()) * 16
            + sum(len(v) for v in self.bridge_nodes.values()) * 16
        )
        self.build_time_ms = (time.perf_counter() - t0) * 1000.0

    # ──────────────────────────────────────────────────────────────────────────
    # Cluster helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _shared_topics(self, a: str, b: str) -> set[str]:
        """Return the set of topic IDs shared between persons a and b."""
        return self.person_clusters.get(a, set()) & self.person_clusters.get(b, set())

    def _bridge_route(self, start_id: str, goal_id: str, max_depth: int):
        """
        Find a path via a bridge node that spans topics of start and goal.

        Iterates bridge candidates (up to 25) that connect at least one topic
        cluster of start_id to one of goal_id, selects the shortest composite
        path (start → bridge → goal), and falls back to unconstrained BFS if
        no bridge route is found.
        """
        start_topics = self.person_clusters.get(start_id, set())
        goal_topics = self.person_clusters.get(goal_id, set())
        candidates: set[str] = set()
        for st in start_topics:
            for gt in goal_topics:
                key = (st, gt) if st <= gt else (gt, st)
                candidates |= self.bridge_nodes.get(key, set())
        best: tuple = ([], [], 0, 0)
        for bridge in list(candidates)[:25]:
            p1, e1, nv1, ee1 = self.bfs_path(
                start_id,
                bridge,
                edge_types=self.PATH_EDGE_TYPES,
                max_depth=max_depth,
            )
            p2, e2, nv2, ee2 = self.bfs_path(
                bridge,
                goal_id,
                edge_types=self.PATH_EDGE_TYPES,
                max_depth=max_depth,
            )
            if p1 and p2:
                nodes = p1 + p2[1:]
                edges = e1 + e2
                cur = (nodes, edges, nv1 + nv2, ee1 + ee2)
                if not best[0] or len(nodes) < len(best[0]):
                    best = cur
        if best[0]:
            return best
        return self.bfs_path(
            start_id,
            goal_id,
            edge_types=self.PATH_EDGE_TYPES,
            max_depth=max_depth,
        )

    def _ivf_route(self, start_id: str, goal_id: str, max_depth: int):
        """
        IVF-style path search: probe the first 2 topic clusters of each endpoint,
        restrict BFS to the union of those clusters, and fall back to unconstrained
        BFS if the restricted search fails.
        """
        probes = set(
            list(self.person_clusters.get(start_id, set()))[:2]
            + list(self.person_clusters.get(goal_id, set()))[:2]
        )
        allowed: set[str] = {start_id, goal_id}
        for tid in probes:
            allowed |= self.topic_clusters.get(tid, set())
        return self.bfs_path(
            start_id,
            goal_id,
            allowed=allowed,
            edge_types=self.PATH_EDGE_TYPES,
            max_depth=max_depth,
        )

    def _clustered_neighbor(
        self,
        seed_id: str,
        allowed: set[str],
        edge_types,
        depth: int,
        limit: int,
    ):
        """
        BFS neighbor search restricted to the topic-cluster neighborhood of seed_id.
        """
        visited = {seed_id}
        frontier = [(seed_id, 0)]
        out: list[str] = []
        out_edges: list[str] = []
        nv = 0
        ee = 0
        while frontier and len(out) < limit:
            nid, d = frontier.pop(0)
            if d >= depth:
                continue
            nv += 1
            for entries in (self.g.get_forward_adj(nid), self.g.get_reverse_adj(nid)):
                for eid, nbr, et in entries:
                    ee += 1
                    if edge_types and et not in edge_types:
                        continue
                    if nbr not in allowed:
                        continue
                    if nbr not in visited:
                        visited.add(nbr)
                        out.append(nbr)
                        out_edges.append(eid)
                        frontier.append((nbr, d + 1))
        return out[:limit], out_edges[:limit], nv, ee

    # ──────────────────────────────────────────────────────────────────────────
    # Public search entry points
    # ──────────────────────────────────────────────────────────────────────────

    def search_path(self, params: dict, variant: str) -> AlgoResult:
        """
        Path search for Q11–Q18.

        variant="scann"    → shared-topic cluster BFS, or bridge-node route
        variant="ivf_flat" → IVF-probe restricted BFS
        """
        algo = AlgoResult(algo=variant, family="scann", variant=variant)
        algo.index_size_bytes = self.index_size_bytes
        algo.build_time_ms = self.build_time_ms

        # ── NEW: set is_ranked from normalization_config ──────────────────────
        # scann    → True  (path nodes are ordered from start to goal)
        # ivf_flat → True  (BFS traversal order is a well-defined sequence)
        algo.is_ranked = is_ranked(variant)

        start_id = params.get("from_id")
        goal_id = params.get("to_id")
        max_depth = params.get("max_depth", 8)

        with _Timer() as t:
            if variant == "scann":
                # PATH FROM has exact shortest-hop semantics. Keep ScaNN as the
                # primary algorithm family, but do not restrict the path to
                # topic clusters because that can hide a shorter communication
                # route through another bridge.
                path, edges, nv, ee = self.bfs_path(
                    start_id,
                    goal_id,
                    edge_types=self.PATH_EDGE_TYPES,
                    max_depth=max_depth,
                )
            else:
                # variant == "ivf_flat"
                path, edges, nv, ee = self._ivf_route(start_id, goal_id, max_depth=max_depth)
                if not path:
                    path, edges, nv, ee = self.bfs_path(
                        start_id,
                        goal_id,
                        edge_types=self.PATH_EDGE_TYPES,
                        max_depth=max_depth,
                    )

            algo.result_ids = path
            algo.result_edges = edges
            algo.nodes_visited = nv
            algo.edges_examined = ee

        t.apply(algo)
        return algo

    def search_neighbor(self, params: dict, variant: str) -> AlgoResult:
        """
        Neighbor search (used when ScaNN is invoked for neighbor-style queries).

        variant="scann"    → cluster-restricted BFS
        variant="ivf_flat" → standard BFS (no cluster restriction)
        """
        algo = AlgoResult(algo=variant, family="scann", variant=variant)
        algo.index_size_bytes = self.index_size_bytes
        algo.build_time_ms = self.build_time_ms

        # ── NEW: set is_ranked from normalization_config ──────────────────────
        algo.is_ranked = is_ranked(variant)

        seed_id = params.get("seed_id")
        depth = params.get("depth", 1)
        limit = params.get("limit", 50)
        edge_types = set(params.get("edge_types") or []) or None

        with _Timer() as t:
            if variant == "scann":
                allowed: set[str] = {seed_id}
                for tid in self.person_clusters.get(seed_id, set()):
                    allowed |= self.topic_clusters.get(tid, set())
                ids, edges, nv, ee = self._clustered_neighbor(
                    seed_id, allowed, edge_types, depth, limit
                )
            else:
                # variant == "ivf_flat"
                ids, edges, nv, ee = self.bfs_neighbors(
                    seed_id, edge_types=edge_types, depth=depth, limit=limit
                )

            algo.result_ids = ids
            algo.result_edges = edges
            algo.nodes_visited = nv
            algo.edges_examined = ee

        t.apply(algo)
        return algo
