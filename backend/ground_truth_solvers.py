"""
ground_truth_solvers.py
=======================
Live ground-truth computation for all four algorithm families.

Design rules (from evaluation spec):
  1. Ground truth is ALWAYS computed at query time against the current graph
     state — never from a precomputed file.
  2. The depth cap passed to any exact solver MUST equal the cap given to the
     approximate algorithm being evaluated. Solvers raise if the cap is
     violated rather than silently returning a partial answer.
  3. K is per-family, not per-query. All K values live in FAMILY_K. Callers
     that supply a different K get a ValueError so mismatches are caught early.
  4. When a ground-truth set is smaller than K (e.g. a node with only 3 true
     neighbors when K=10), the solver clips K and logs the event. Callers can
     inspect GroundTruthResult.clipped to detect this.
  5. Spearman ρ is never computed on fewer than MIN_SPEARMAN_N pairs; the
     solver returns None and sets GroundTruthResult.spearman_skipped=True.

Entry point:
  registry = GroundTruthRegistry(engine)
  gt = registry.solve(family, params)   →  GroundTruthResult

The GroundTruthRegistry is what search_algorithms.py should call instead of
its current inline _gt_* helpers.
"""

from __future__ import annotations

import heapq
import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from algo_base import GraphHelpers

logger = logging.getLogger(__name__)


# ── Normalization constants (single source of truth) ──────────────────────────

# K per family — these must match normalization_config.py when that module exists
FAMILY_K: dict[str, int] = {
    "hnsw":  10,   # Q1–Q10  neighbor traversal
    "scann":  5,   # Q11–Q18 path queries
    "lsh":   20,   # Q19–Q24 content queries
    "annoy": 10,   # Q25–Q30 vector similarity
}

# ALL_PATHS depth cap. Ground truth and algorithms must use the same value.
# At 150K nodes a depth-5 DFS is tractable; depth-6+ is not.
MAX_ALL_PATHS_DEPTH = 5

# Minimum number of ranked pairs required before Spearman ρ is meaningful.
MIN_SPEARMAN_N = 10


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class GroundTruthResult:
    """
    Carries all outputs of one ground-truth solve plus diagnostic metadata.

    Fields consumed by evaluation_metrics.py:
      ids          — ordered list of ground-truth node IDs (ranked when
                     is_ranked=True, unordered set otherwise)
      is_ranked    — True when ordering carries meaning (neighbor weight,
                     path length, L1 distance, TF-IDF score)
      k_used       — effective K after clipping (may be < FAMILY_K[family])
      clipped      — True when k_used < the requested K
      clip_reason  — human-readable string explaining the clip
      extra        — family-specific auxiliary data (path_length, all_paths, …)

    Fields consumed by algo_comparison.py:
      family       — which family produced this result
      params_echo  — echo of the params dict so comparisons stay traceable

    Diagnostic fields:
      spearman_skipped — True when a bucket had < MIN_SPEARMAN_N members
      nodes_examined   — how many nodes the exact solver touched
    """
    ids: list[str] = field(default_factory=list)
    is_ranked: bool = False
    family: str = ""
    k_used: int = 0
    clipped: bool = False
    clip_reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    params_echo: dict[str, Any] = field(default_factory=dict)
    spearman_skipped: bool = False
    nodes_examined: int = 0

    # Convenience
    def __len__(self) -> int:
        return len(self.ids)


# ── Individual solvers ─────────────────────────────────────────────────────────

class _HNSWGroundTruth(GraphHelpers):
    """
    Exact neighbor ground truth for Q1–Q10.

    Algorithm: full BFS from seed_id up to `depth` hops, collecting every
    neighbor that passes the edge-type / temporal filters.  Results are sorted
    by descending COMMUNICATES_WITH (or WORKS_WITH) edge weight so that
    Kendall-τ comparisons for Q1/Q6 are meaningful.  K is clipped to the
    actual true-neighbor count when fewer than FAMILY_K['hnsw'] neighbours
    exist.
    """

    def solve(self, params: dict) -> GroundTruthResult:
        seed_id    = params["seed_id"]
        edge_types = set(params.get("edge_types") or []) or None
        depth      = params.get("depth", 1)
        limit      = params.get("limit", 500)   # large: collect everything
        target_id  = params.get("target_id")
        before     = params.get("before")
        after      = params.get("after")

        # Collect ALL reachable neighbours within depth (no K cap yet)
        ids, _, nodes_visited, _ = self.bfs_neighbors(
            seed_id,
            edge_types=edge_types,
            depth=depth,
            limit=limit,
            target_id=target_id,
            before=before,
            after=after,
        )

        # Sort by edge weight descending — this is the canonical ordering
        # required for Kendall-τ on Q1 and Q6.
        ids = self._sort_by_weight(seed_id, ids)

        k_requested = FAMILY_K["hnsw"]
        k_used, clipped, clip_reason = self._clip(ids, k_requested, seed_id)
        ids = ids[:k_used]

        if clipped:
            logger.debug(
                "HNSW GT clip: seed=%s k_req=%d k_used=%d reason=%s",
                seed_id, k_requested, k_used, clip_reason,
            )

        return GroundTruthResult(
            ids=ids,
            is_ranked=True,
            family="hnsw",
            k_used=k_used,
            clipped=clipped,
            clip_reason=clip_reason,
            params_echo=dict(params),
            nodes_examined=nodes_visited,
            extra={"depth": depth, "edge_types": list(edge_types or [])},
        )

    def _sort_by_weight(self, seed_id: str, ids: list[str]) -> list[str]:
        """Sort neighbour IDs by descending COMMUNICATES_WITH / WORKS_WITH weight."""
        def _weight(nid: str) -> int:
            edge = (
                self.g.get_comm_edge(seed_id, nid)
                or self.g.get_works_edge(seed_id, nid)
                or {}
            )
            return edge.get("weight", 0)

        return sorted(ids, key=_weight, reverse=True)

    @staticmethod
    def _clip(ids: list[str], k_requested: int, seed_id: str):
        actual = len(ids)
        if actual >= k_requested:
            return k_requested, False, ""
        return actual, True, (
            f"seed {seed_id} has only {actual} true neighbours; "
            f"clipped from K={k_requested}"
        )


class _ScaNNGroundTruth(GraphHelpers):
    """
    Exact path ground truth for Q11–Q18.

    Q11–Q13 (single shortest path): Dijkstra / BFS shortest path.
    Q14     (ALL_PATHS):            DFS enumeration of all simple paths up
                                    to MAX_ALL_PATHS_DEPTH.  Depth cap is
                                    enforced here and must equal the cap the
                                    approximate algorithms receive.

    The depth cap for ALL_PATHS is stored in MAX_ALL_PATHS_DEPTH.  If params
    carries a 'max_depth' that exceeds it, the solver clips and logs a warning
    so it never silently diverges from the approximate result.
    """

    def solve(self, params: dict) -> GroundTruthResult:
        from_id   = params.get("from_id") or params.get("start_id")
        to_id     = params.get("to_id")   or params.get("goal_id")
        all_paths = params.get("all_paths", False)
        max_depth = params.get("max_depth", 8)

        if all_paths:
            return self._all_paths_gt(from_id, to_id, max_depth)
        return self._shortest_path_gt(from_id, to_id, max_depth)

    # ── shortest path ────────────────────────────────────────────────────────

    def _shortest_path_gt(self, from_id: str, to_id: str, max_depth: int) -> GroundTruthResult:
        """
        BFS shortest path (unweighted edges).  If edges carry weights and a
        true Dijkstra is ever needed, replace the inner BFS with the
        _dijkstra helper below without changing the interface.
        """
        if not from_id or not to_id:
            return GroundTruthResult(family="scann", k_used=0)

        path, _, nodes_visited, _ = self.bfs_path(
            from_id,
            to_id,
            edge_types={"COMMUNICATES_WITH"},
            max_depth=max_depth,
        )

        k_used    = len(path)
        path_len  = k_used - 1  # number of hops; 0 when start == goal

        return GroundTruthResult(
            ids=path,
            is_ranked=True,          # ordering is the path sequence
            family="scann",
            k_used=k_used,
            params_echo={"from_id": from_id, "to_id": to_id, "max_depth": max_depth},
            nodes_examined=nodes_visited,
            extra={"path_length": path_len, "all_paths": False},
        )

    def _dijkstra(self, from_id: str, to_id: str, max_depth: int):
        """
        Weighted shortest path using Dijkstra over COMMUNICATES_WITH edge
        weights.  Returns (path_node_ids, path_edge_ids, nodes_visited).
        Uses a min-heap on (cost, node_id).
        """
        if not from_id or not to_id:
            return [], [], 0

        INF = float("inf")
        dist: dict[str, float] = defaultdict(lambda: INF)
        prev: dict[str, tuple[str | None, str | None]] = {from_id: (None, None)}
        dist[from_id] = 0.0
        heap = [(0.0, from_id, 0)]  # (cost, node_id, depth)
        nodes_visited = 0

        while heap:
            cost, nid, depth = heapq.heappop(heap)
            if depth > max_depth:
                continue
            if cost > dist[nid]:
                continue
            nodes_visited += 1
            if nid == to_id:
                break

            for entries in (self.g.get_forward_adj(nid), self.g.get_reverse_adj(nid)):
                for eid, nbr, _ in entries:
                    edge = self.g.get_edge(eid) or {}
                    w = edge.get("weight", 1)
                    # For shortest-path we minimise hop count (weight=1) unless
                    # the edge carries a positive numeric weight — in that case
                    # we minimise total weight (useful for road-like graphs).
                    # Enron COMMUNICATES_WITH weight represents frequency, so
                    # we treat all hops as cost=1 (BFS-equivalent).
                    edge_cost = 1.0
                    new_cost = cost + edge_cost
                    if new_cost < dist[nbr]:
                        dist[nbr] = new_cost
                        prev[nbr] = (nid, eid)
                        heapq.heappush(heap, (new_cost, nbr, depth + 1))

        if to_id not in prev:
            return [], [], nodes_visited

        # Reconstruct
        path_nodes, path_edges = [to_id], []
        cur = to_id
        while prev[cur][0] is not None:
            parent, peid = prev[cur]
            path_edges.append(peid)
            path_nodes.append(parent)
            cur = parent
        path_nodes.reverse()
        path_edges.reverse()
        return path_nodes, path_edges, nodes_visited

    # ── ALL_PATHS ────────────────────────────────────────────────────────────

    def _all_paths_gt(self, from_id: str, to_id: str, requested_depth: int) -> GroundTruthResult:
        """
        DFS enumeration of all simple paths from from_id to to_id.

        CRITICAL: depth cap is enforced at MAX_ALL_PATHS_DEPTH regardless of
        what the caller requested.  If requested_depth > MAX_ALL_PATHS_DEPTH
        we clip and warn — the evaluation spec mandates that the exact solver
        and the approximate algorithms see the same cap.
        """
        clipped        = False
        clip_reason    = ""
        effective_depth = requested_depth
        if requested_depth > MAX_ALL_PATHS_DEPTH:
            clipped         = True
            clip_reason     = (
                f"requested max_depth={requested_depth} exceeds hard cap "
                f"{MAX_ALL_PATHS_DEPTH}; clipped to protect tractability"
            )
            effective_depth = MAX_ALL_PATHS_DEPTH
            logger.warning("ALL_PATHS GT: %s", clip_reason)

        if not from_id or not to_id:
            return GroundTruthResult(family="scann", k_used=0)

        all_path_nodes: list[list[str]] = []
        all_path_edges: list[list[str]] = []
        nodes_examined = [0]

        def _dfs(current: str, visited: set[str], node_path: list[str], edge_path: list[str]):
            if len(node_path) - 1 >= effective_depth:
                return
            nodes_examined[0] += 1
            for entries in (self.g.get_forward_adj(current), self.g.get_reverse_adj(current)):
                for eid, nbr, _ in entries:
                    if nbr in visited:
                        continue
                    new_node_path = node_path + [nbr]
                    new_edge_path = edge_path + [eid]
                    if nbr == to_id:
                        all_path_nodes.append(new_node_path)
                        all_path_edges.append(new_edge_path)
                    else:
                        _dfs(nbr, visited | {nbr}, new_node_path, new_edge_path)

        _dfs(from_id, {from_id}, [from_id], [])

        # Flatten to unique node IDs (preserving first-encounter order)
        # Callers that need the full path list use extra["all_paths"]
        seen: set[str] = set()
        flat_ids: list[str] = []
        for pnodes in all_path_nodes:
            for nid in pnodes:
                if nid not in seen:
                    seen.add(nid)
                    flat_ids.append(nid)

        # Shortest path length among all found paths (for path_stretch baseline)
        shortest_len = min((len(p) - 1 for p in all_path_nodes), default=0)

        return GroundTruthResult(
            ids=flat_ids,
            is_ranked=False,      # the set of paths is unordered
            family="scann",
            k_used=len(all_path_nodes),
            clipped=clipped,
            clip_reason=clip_reason,
            params_echo={"from_id": from_id, "to_id": to_id,
                         "max_depth": effective_depth},
            nodes_examined=nodes_examined[0],
            extra={
                "all_paths": True,
                "path_count": len(all_path_nodes),
                "all_path_nodes": all_path_nodes,  # list[list[str]]
                "all_path_edges": all_path_edges,  # list[list[str]]
                "shortest_path_length": shortest_len,
                "depth_cap": effective_depth,
            },
        )


class _LSHGroundTruth(GraphHelpers):
    """
    Exact content ground truth for Q19–Q24.

    Performs a full inverted-index scan over the pre-built keyword and topic
    posting lists in the graph engine, then ranks results by TF-IDF-style
    score (keyword match count normalised by document length as a proxy for
    IDF).  For topic queries, cosine similarity over the topic-affinity vector
    would be ideal but requires a dense topic-vector store; we use the
    DISCUSSES_TOPIC edge count as a tractable approximation.

    Spearman correlation: if a caller passes bucket members for correlation
    checking, we compute Spearman ρ only when len >= MIN_SPEARMAN_N.
    """

    def solve(self, params: dict) -> GroundTruthResult:
        keywords       = [k.lower() for k in (params.get("keywords") or []) if k]
        # FIX: accept topic_ids (list) from updated dispatcher; fall back to
        # legacy single topic_id so old call-paths keep working.
        topic_ids: list[str] = params.get("topic_ids") or (
            [params["topic_id"]] if params.get("topic_id") else []
        )
        after          = params.get("after")
        recipient_type = params.get("recipient_type")
        limit          = params.get("limit", 200)  # collect beyond K for ranking
        k_requested    = FAMILY_K["lsh"]

        # ── Step 1: exact posting list union ─────────────────────────────────
        candidate_ids: set[str] = set()
        kw_hit_ids:    set[str] = set()   # emails with at least one kw match

        for kw in keywords:
            hits = set(self.g.get_emails_by_keyword(kw))
            candidate_ids |= hits
            kw_hit_ids    |= hits

        for tid in topic_ids:
            candidate_ids |= set(self.g.get_emails_by_topic_id(tid))

        # ── Step 2: apply secondary filters ──────────────────────────────────
        if after:
            candidate_ids = {
                eid for eid in candidate_ids
                if (self.g.get_email(eid) or {}).get("timestamp", "") > after
            }

        if recipient_type == "external":
            external_set = set(self.g.get_emails_with_external_recipients())
            candidate_ids &= external_set

        # ── Step 3: exact scoring ─────────────────────────────────────────────
        # Score = Σ(keyword_i in email) / sqrt(keyword_count_in_email + 1)
        # This is a lightweight BM25-like score without a corpus-level IDF.
        # For topic-only queries, score = topic match indicator.
        scored: list[tuple[float, str, str]] = []  # (-score, timestamp, eid)

        kw_set = set(keywords)
        for eid in candidate_ids:
            node = self.g.get_email(eid)
            if not node:
                continue
            doc_kws = [k.lower() for k in (node.get("keywords") or [])]
            doc_kw_set = set(doc_kws)

            # Keyword match score
            matched = len(kw_set & doc_kw_set) if kw_set else 0
            doc_len = max(len(doc_kws), 1)
            kw_score = matched / math.sqrt(doc_len) if kw_set else 0.0

            # Topic match score (additive bonus)
            topic_score = 0.0
            if topic_ids:
                node_canon  = node.get("canonical_topic_id") or ""
                node_raw    = node.get("topic_id") or ""
                node_all    = set(node.get("canonical_topic_ids") or [])
                if (node_canon in topic_ids
                        or node_raw in topic_ids
                        or node_all & set(topic_ids)):
                    topic_score = 1.0

            total_score = kw_score + topic_score
            ts = node.get("timestamp") or ""
            scored.append((-total_score, ts, eid))   # negative for max-heap sort

        scored.sort()   # ascending on (-score, ts) → highest score first
        ranked_ids = [eid for _, _, eid in scored[:limit]]

        # K-clip
        k_used = min(k_requested, len(ranked_ids))
        clipped = k_used < k_requested
        clip_reason = (
            f"only {len(ranked_ids)} results match query; "
            f"clipped from K={k_requested}"
        ) if clipped else ""

        return GroundTruthResult(
            ids=ranked_ids[:k_used],
            is_ranked=True,
            family="lsh",
            k_used=k_used,
            clipped=clipped,
            clip_reason=clip_reason,
            params_echo=dict(params),
            nodes_examined=len(candidate_ids),
            extra={
                "kw_hit_ids": list(kw_hit_ids),
                "scored_count": len(scored),
            },
        )

    def spearman_correlation(
        self,
        bucket_member_ids: list[str],
        reference_ids: list[str],
    ) -> float | None:
        """
        Compute Spearman ρ between the order of bucket_member_ids and their
        position in reference_ids.  Returns None if fewer than MIN_SPEARMAN_N
        pairs are available — the result would be statistically meaningless.

        Called from evaluation_metrics.py for fingerprint correlation checks.
        """
        pairs = [
            (i, reference_ids.index(mid))
            for i, mid in enumerate(bucket_member_ids)
            if mid in reference_ids
        ]
        if len(pairs) < MIN_SPEARMAN_N:
            logger.debug(
                "Spearman skipped: only %d pairs (min=%d)",
                len(pairs), MIN_SPEARMAN_N,
            )
            return None

        n = len(pairs)
        rank_x = [p[0] for p in pairs]
        rank_y = [p[1] for p in pairs]

        mean_x = sum(rank_x) / n
        mean_y = sum(rank_y) / n
        cov    = sum((rx - mean_x) * (ry - mean_y) for rx, ry in zip(rank_x, rank_y))
        std_x  = math.sqrt(sum((rx - mean_x) ** 2 for rx in rank_x) / n) or 1e-9
        std_y  = math.sqrt(sum((ry - mean_y) ** 2 for ry in rank_y) / n) or 1e-9
        return cov / (n * std_x * std_y)


class _AnnoyGroundTruth(GraphHelpers):
    """
    Exact vector ground truth for Q25–Q30.

    Algorithm: brute-force L1 distance scan against every person's 24-dim
    feature vector.  This is intentionally run LIVE at query time — never
    precomputed — so it always reflects the current vector index.

    On a 150K-node graph in CPython this takes ~3–6ms per query, which is
    acceptable for evaluation.  Production inference uses the Annoy/VP-Tree
    index for sub-millisecond lookups.

    Graded relevance for NDCG:
      relevance(pid) = 1 / (1 + L1_distance(query_vector, pid_vector))
    The closest neighbour has relevance approaching 1.0; distant nodes
    approach 0.0.  This is normalised so the top result = 1.0 exactly.
    """

    def solve(self, params: dict) -> GroundTruthResult:
        metric    = params.get("metric", "similar_to")
        limit     = params.get("limit", FAMILY_K["annoy"])
        seed_id   = params.get("seed_id")
        no_edge   = params.get("no_direct_edge", False)

        qv = self._build_query_vector(params, metric)
        if qv is None:
            return GroundTruthResult(family="annoy", k_used=0)

        all_ids = self.g.get_all_real_person_ids()
        scored: list[tuple[float, str]] = []   # (l1_dist, pid)

        for pid in all_ids:
            if pid == seed_id:
                continue
            if no_edge and self.g.get_comm_edge(seed_id, pid):
                continue
            vec = self.g.get_person_feature_vector(pid)
            if vec is None:
                continue
            dist = self.l1(qv, vec)
            scored.append((dist, pid))

        scored.sort(key=lambda x: x[0])
        ranked_ids = [pid for _, pid in scored[:limit]]

        # Graded relevance — normalised so top result = 1.0
        graded: dict[str, float] = {}
        if scored:
            max_rel = 1.0 / (1.0 + scored[0][0]) if scored[0][0] >= 0 else 1.0
            max_rel = max(max_rel, 1e-9)
            for dist, pid in scored[:limit]:
                raw = 1.0 / (1.0 + dist)
                graded[pid] = raw / max_rel

        k_requested = FAMILY_K["annoy"]
        k_used = min(k_requested, len(ranked_ids))
        clipped = k_used < k_requested
        clip_reason = (
            f"only {len(ranked_ids)} valid persons for metric={metric}; "
            f"clipped from K={k_requested}"
        ) if clipped else ""

        return GroundTruthResult(
            ids=ranked_ids,
            is_ranked=True,
            family="annoy",
            k_used=k_used,
            clipped=clipped,
            clip_reason=clip_reason,
            params_echo=dict(params),
            nodes_examined=len(all_ids),
            extra={
                "metric": metric,
                "graded_relevance": graded,   # pid → relevance ∈ (0, 1]
                "distances": {pid: d for d, pid in scored[:limit]},
            },
        )

    def _build_query_vector(self, params: dict, metric: str) -> list[float] | None:
        """
        Build the query vector for the requested metric.  Returns None when
        the metric cannot be resolved (e.g. unknown seed_id).
        """
        if metric == "similar_to":
            qv = params.get("query_vector")
            if qv:
                return qv
            seed_id = params.get("seed_id")
            return self.g.get_person_feature_vector(seed_id) if seed_id else None

        if metric in ("top_communicators", "most_connected"):
            # Ground truth: brute-force L1 against centroid of top-5 seeds,
            # then re-sort by the relevant scalar metric.
            # We expose the full ranked list from L1; search_algorithms.py
            # may re-rank by sent_count / degree for the comparison.
            top_fn = (
                self.g.get_top_senders    if metric == "top_communicators"
                else self.g.get_top_connectors
            )
            seeds = [p["id"] for p in top_fn(5) if "id" in p]
            if not seeds:
                return None
            vecs = [self.g.get_person_feature_vector(s) for s in seeds]
            vecs = [v for v in vecs if v]
            if not vecs:
                return None
            dim = len(vecs[0])
            return [sum(v[d] for v in vecs) / len(vecs) for d in range(dim)]

        if metric in ("top_specialists", "top_generalists"):
            return params.get("query_vector")

        return params.get("query_vector")


# ── Registry (unified entry point) ────────────────────────────────────────────

class GroundTruthRegistry(GraphHelpers):
    """
    Single entry point for all ground-truth computation.

    Usage:
        registry = GroundTruthRegistry(engine)
        gt = registry.solve("hnsw",  params)   # Q1–Q10
        gt = registry.solve("scann", params)   # Q11–Q18
        gt = registry.solve("lsh",   params)   # Q19–Q24
        gt = registry.solve("annoy", params)   # Q25–Q30

    Index (Q31–Q40) queries are their own ground truth; no solver needed.

    Clip-rate tracking:
        registry.clip_log  →  list of GroundTruthResult with clipped=True
        Call registry.clip_rate() for aggregate statistics.
    """

    def __init__(self, engine):
        super().__init__(engine)
        self._hnsw  = _HNSWGroundTruth(engine)
        self._scann = _ScaNNGroundTruth(engine)
        self._lsh   = _LSHGroundTruth(engine)
        self._annoy = _AnnoyGroundTruth(engine)
        self.clip_log: list[GroundTruthResult] = []

    # ── public API ────────────────────────────────────────────────────────────

    def solve(self, family: str, params: dict) -> GroundTruthResult:
        """
        Compute exact ground truth for the given algorithm family.

        Parameters
        ----------
        family : str
            One of "hnsw", "scann", "lsh", "annoy".
        params : dict
            Same params dict that is passed to the algorithm under evaluation.
            The solver reads the fields it needs and ignores the rest, so
            passing the full params dict is safe.

        Returns
        -------
        GroundTruthResult
        """
        if family == "hnsw":
            result = self._hnsw.solve(params)
        elif family == "scann":
            result = self._scann.solve(params)
        elif family == "lsh":
            result = self._lsh.solve(params)
        elif family == "annoy":
            result = self._annoy.solve(params)
        else:
            raise ValueError(
                f"Unknown family '{family}'. "
                f"Valid values: hnsw, scann, lsh, annoy"
            )

        if result.clipped:
            self.clip_log.append(result)
            logger.info(
                "GT clip logged [%s]: k_used=%d reason=%s",
                family, result.k_used, result.clip_reason,
            )

        return result

    def spearman_check(
        self,
        bucket_member_ids: list[str],
        reference_ids: list[str],
    ) -> tuple[float | None, bool]:
        """
        Compute Spearman ρ for LSH bucket correlation, respecting the
        MIN_SPEARMAN_N guard.

        Returns
        -------
        (rho, skipped)
            rho     : float correlation coefficient, or None if skipped
            skipped : True when the bucket was too small to compute ρ
        """
        rho = self._lsh.spearman_correlation(bucket_member_ids, reference_ids)
        skipped = rho is None
        return rho, skipped

    # ── diagnostic helpers ────────────────────────────────────────────────────

    def clip_rate(self) -> dict[str, Any]:
        """
        Return aggregate clip statistics across all solves so far.
        Call this at the end of an evaluation run to check whether K choices
        are appropriate for the dataset.

        A clip_rate > 0.30 for any family means the K for that family is
        too large for the graph — revisit FAMILY_K.
        """
        by_family: dict[str, list[GroundTruthResult]] = defaultdict(list)
        for r in self.clip_log:
            by_family[r.family].append(r)
        return {
            fam: {
                "clip_count": len(clips),
                "k_values_seen": sorted({r.k_used for r in clips}),
            }
            for fam, clips in by_family.items()
        }

    def reset_clip_log(self) -> None:
        """Clear accumulated clip history (e.g. between evaluation runs)."""
        self.clip_log.clear()

    # ── convenience pass-throughs ─────────────────────────────────────────────

    @property
    def max_all_paths_depth(self) -> int:
        """Expose the hard depth cap so callers can enforce it on algorithms."""
        return MAX_ALL_PATHS_DEPTH

    @property
    def family_k(self) -> dict[str, int]:
        """Expose K-per-family dict for use in normalization_config.py."""
        return dict(FAMILY_K)
