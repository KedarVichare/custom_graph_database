"""
algo_base.py
============
Shared result containers, timers, metrics, and helper routines for the
40-query / 8-algorithm Enron graph engine.

Changes from previous version
------------------------------
1. AlgoResult.is_ranked (bool, default False)
   Added per the design doc and normalization_config.IS_RANKED_BY_ALGO.
   Each algorithm module sets this on the result it returns:
       result.is_ranked = is_ranked(variant)   # from normalization_config
   The metrics layer gates NDCG on this field so it is never computed for
   unranked outputs (LSH / SimHash).

2. AlgoResult.to_trace() now includes is_ranked so the dispatcher surfaces it.

3. AlgoFamilyCompare.ground_truth replaced with ground_truth_ids: list[str]
   and ground_truth_is_ranked: bool
   The old ground_truth: dict was a loose bag that callers had to know how to
   unpack.  ground_truth_ids is the canonical identifier list used by every
   metric; ground_truth_is_ranked gates Kendall τ at the comparison layer.

4. GraphHelpers.kendall_tau_from_ranked_ids — the existing naive implementation
   is KEPT for backward compatibility (evaluation_metrics._hnsw_metrics called
   it for edge_weight_ordering_accuracy on historical code paths).

5. GraphHelpers.partial_kendall_tau_from_ranked_ids — NEW method implementing
   the partial Kendall τ formula that penalises missing items.
   When the algorithm returns fewer than K results, missing items are treated
   as discordant pairs against every item in ground truth that the algorithm
   did not return, rather than being silently dropped.
   This is the correct formula for Q1 / Q6 (edge_weight_ordering_accuracy)
   and is what algo_comparison._partial_kendall_tau already implements as a
   module-level function.  Centralising it here avoids duplication.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import math
import time
import tracemalloc
from typing import Any, Iterable


@dataclass
class AlgoResult:
    algo: str
    family: str
    variant: str
    result_ids: list[str] = field(default_factory=list)
    result_edges: list[str] = field(default_factory=list)
    nodes_visited: int = 0
    edges_examined: int = 0
    time_ms: float = 0.0
    memory_bytes: int = 0
    index_size_bytes: int = 0
    build_time_ms: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)
    # ── NEW ──────────────────────────────────────────────────────────────────
    # Set by each algorithm module via normalization_config.is_ranked(variant).
    # False by default so that a module that forgets to set it does NOT silently
    # enable NDCG — the safe failure mode is to skip NDCG, not to compute it
    # on an unranked set.
    is_ranked: bool = False

    def to_trace(self) -> dict[str, Any]:
        return {
            "algo": self.algo,
            "family": self.family,
            "variant": self.variant,
            "result_count": len(self.result_ids),
            "node_count": len(self.result_ids),
            "edge_count": len(self.result_edges),
            "nodes_visited": self.nodes_visited,
            "edges_examined": self.edges_examined,
            "time_ms": round(self.time_ms, 3),
            "memory_bytes": self.memory_bytes,
            "index_size_bytes": self.index_size_bytes,
            "build_time_ms": round(self.build_time_ms, 3),
            "metrics": self.metrics,
            "notes": self.notes,
            # ── NEW ──────────────────────────────────────────────────────────
            "is_ranked": self.is_ranked,
        }


@dataclass
class AlgoFamilyCompare:
    family: str
    primary: str
    secondary: str
    primary_result: AlgoResult
    secondary_result: AlgoResult
    # ── CHANGED ──────────────────────────────────────────────────────────────
    # Old field:  ground_truth: dict[str, Any]
    #   — loose bag, callers had to know the internal key names.
    # New fields:
    #   ground_truth_ids        — the canonical list used by every recall/NDCG
    #                             metric; replaces ground_truth["ids"].
    #   ground_truth_is_ranked  — gates Kendall τ at the comparison layer;
    #                             replaces ground_truth.get("ranked", False).
    # If existing call-sites pass ground_truth as a dict, migrate them to pass
    # these two fields directly.
    ground_truth_ids: list[str] = field(default_factory=list)
    ground_truth_is_ranked: bool = False

    def traces(self) -> list[dict[str, Any]]:
        return [self.primary_result.to_trace(), self.secondary_result.to_trace()]


class _Timer:
    def __enter__(self):
        tracemalloc.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        _, self.peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    def apply(self, result: AlgoResult) -> None:
        result.time_ms = self.elapsed_ms
        result.memory_bytes = self.peak


class GraphHelpers:
    def __init__(self, engine):
        self.g = engine

    @staticmethod
    def canonical_pair(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    @staticmethod
    def safe_div(num: float, den: float) -> float:
        return 0.0 if not den else num / den

    @staticmethod
    def l1(v1: Iterable[float] | None, v2: Iterable[float] | None) -> float:
        if v1 is None or v2 is None:
            return float("inf")
        a = list(v1)
        b = list(v2)
        if len(a) != len(b):
            return float("inf")
        return float(sum(abs(x - y) for x, y in zip(a, b)))

    @staticmethod
    def jaccard(a: set[Any], b: set[Any]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def kendall_tau_from_ranked_ids(pred: list[str], truth: list[str]) -> float:
        """
        Naive Kendall τ — counts concordant/discordant pairs among items that
        appear in BOTH pred and truth.  Items present in truth but absent from
        pred are silently dropped, which inflates the score when pred is shorter
        than truth.

        Kept for backward compatibility.  For correct evaluation use
        ``partial_kendall_tau_from_ranked_ids`` which penalises missing items.
        """
        common = [x for x in pred if x in set(truth)]
        if len(common) < 2:
            return 1.0 if common else 0.0
        pos = {x: i for i, x in enumerate(truth)}
        concordant = 0
        discordant = 0
        for i in range(len(common)):
            for j in range(i + 1, len(common)):
                a, b = common[i], common[j]
                if pos[a] < pos[b]:
                    concordant += 1
                else:
                    discordant += 1
        total = concordant + discordant
        return 0.0 if total == 0 else (concordant - discordant) / total

    @staticmethod
    def partial_kendall_tau_from_ranked_ids(pred: list[str], truth: list[str]) -> float:
        """
        Partial Kendall τ — penalises items present in truth but missing from pred.

        Design doc requirement
        ----------------------
        "If the algorithm returns fewer than K results, you must use the partial
        Kendall τ formula, which penalises missing items.  Do not truncate ground
        truth to match — that would artificially inflate the score."

        Formula
        -------
        For every ordered pair (a, b) drawn from truth (i.e. truth-rank(a) <
        truth-rank(b)):

          - If both a and b appear in pred:
              concordant   if pred-rank(a) < pred-rank(b)
              discordant   otherwise
          - If a appears in pred but b does not, or vice versa:
              discordant   (missing item treated as ranked last / penalised)
          - If neither appears in pred:
              skipped      (no information about their relative order)

        Total pairs = C + D (only pairs where at least one is in pred).
        τ = (C - D) / max(total, 1)

        Edge cases
        ----------
        - pred empty                    → 0.0
        - fewer than 2 truth items      → 1.0 (trivially correct)
        - pred contains items not in truth (noise) → ignored in pair counting
        """
        if not pred:
            return 0.0
        if len(truth) < 2:
            return 1.0

        truth_pos: dict[str, int] = {x: i for i, x in enumerate(truth)}
        pred_set: set[str] = set(pred)
        pred_pos: dict[str, int] = {x: i for i, x in enumerate(pred)}

        concordant = 0
        discordant = 0

        for i in range(len(truth)):
            for j in range(i + 1, len(truth)):
                a = truth[i]
                b = truth[j]
                a_in = a in pred_set
                b_in = b in pred_set

                if not a_in and not b_in:
                    # No information — skip
                    continue
                elif a_in and b_in:
                    # Both present — check ordering
                    if pred_pos[a] < pred_pos[b]:
                        concordant += 1
                    else:
                        discordant += 1
                else:
                    # One missing — penalise as discordant
                    discordant += 1

        total = concordant + discordant
        return 0.0 if total == 0 else (concordant - discordant) / total

    @staticmethod
    def ndcg_at_k(
        pred: list[str],
        truth: list[str],
        k: int = 10,
        graded_relevance: dict[str, float] | None = None,
    ) -> float:
        """
        NDCG@K with graded or binary relevance.

        graded_relevance (required for vector/annoy queries)
        -----------------------------------------------------
        Dict mapping node_id → relevance ∈ (0, 1], produced by
        _AnnoyGroundTruth as 1/(1+L1_dist) normalised so top result = 1.0.
        Using this gives a smooth relevance curve that NDCG can use
        meaningfully.  Without it, NDCG collapses toward Precision@K.

        Binary fallback (all other families)
        -------------------------------------
        When graded_relevance is None, relevance is 1/(1+rank_in_truth) for
        items present in truth[:k], 0 otherwise.  This preserves the original
        behaviour for hnsw/scann/lsh families where L1 distances are not
        available.

        Caller responsibility
        ---------------------
        This method does not gate on is_ranked — the caller (evaluation_metrics,
        algo_comparison) is responsible for checking result.is_ranked before
        calling this.  Do not call ndcg_at_k for unranked outputs.
        """
        if graded_relevance is not None:
            # Graded path — design doc requirement for annoy/vector queries
            gt_set = set(truth[:k])
            dcg = 0.0
            for i, nid in enumerate(pred[:k], start=1):
                rel = graded_relevance.get(nid, 0.0) if nid in gt_set else 0.0
                dcg += rel / math.log2(i + 1)
            idcg = 0.0
            # Ideal ordering: sort GT by relevance descending
            ideal = sorted(
                ((graded_relevance.get(nid, 0.0), nid) for nid in truth[:k]),
                reverse=True,
            )
            for i, (rel, _) in enumerate(ideal, start=1):
                idcg += rel / math.log2(i + 1)
            return 0.0 if idcg == 0 else dcg / idcg
        else:
            # Binary fallback — original behaviour preserved
            truth_pos = {nid: i for i, nid in enumerate(truth[:k])}
            dcg = 0.0
            for i, nid in enumerate(pred[:k], start=1):
                rel = 1.0 / (1 + truth_pos[nid]) if nid in truth_pos else 0.0
                dcg += rel / math.log2(i + 1)
            idcg = 0.0
            for i, nid in enumerate(truth[:k], start=1):
                rel = 1.0 / (1 + truth_pos[nid])
                idcg += rel / math.log2(i + 1)
            return 0.0 if idcg == 0 else dcg / idcg

    @staticmethod
    def overlap_at_k(pred: list[str], truth: list[str], k: int = 10) -> float:
        p = set(pred[:k])
        t = set(truth[:k])
        return GraphHelpers.jaccard(p, t)

    def collect_edges_between(self, node_ids: Iterable[str]) -> list[str]:
        node_set = set(node_ids)
        edge_ids: set[str] = set()
        for nid in node_set:
            for eid, nbr, _ in self.g.get_forward_adj(nid):
                if nbr in node_set:
                    edge_ids.add(eid)
            for eid, nbr, _ in self.g.get_reverse_adj(nid):
                if nbr in node_set:
                    edge_ids.add(eid)
        return list(edge_ids)

    def bfs_neighbors(
        self,
        seed_id: str,
        edge_types: set[str] | None = None,
        depth: int = 1,
        limit: int = 50,
        target_id: str | None = None,
        before: str | None = None,
        after: str | None = None,
    ) -> tuple[list[str], list[str], int, int]:
        visited = {seed_id}
        out: list[str] = []
        out_edges: list[str] = []
        q = deque([(seed_id, 0)])
        nodes_visited = 0
        edges_examined = 0
        bidir = {"COMMUNICATES_WITH", "WORKS_WITH", "REPLIED_TO"}
        while q and len(out) < limit:
            nid, d = q.popleft()
            if d >= depth:
                continue
            nodes_visited += 1
            scans = [self.g.get_forward_adj(nid)]
            if edge_types is None or bidir & edge_types:
                scans.append(self.g.get_reverse_adj(nid))
            for entries in scans:
                for eid, nbr, et in entries:
                    edges_examined += 1
                    if edge_types and et not in edge_types:
                        continue
                    edge = self.g.get_edge(eid) or {}
                    if before:
                        candidate = edge.get("last_contact") or edge.get("timestamp") or ""
                        if candidate and candidate >= before:
                            continue
                    if after:
                        candidate = edge.get("first_contact") or edge.get("timestamp") or ""
                        if candidate and candidate <= after:
                            continue
                    if target_id and nbr != target_id and d == 0:
                        pass
                    if nbr not in visited:
                        visited.add(nbr)
                        out.append(nbr)
                        out_edges.append(eid)
                        if target_id and nbr == target_id:
                            return out, out_edges, nodes_visited, edges_examined
                        q.append((nbr, d + 1))
                        if len(out) >= limit:
                            break
                if len(out) >= limit:
                    break
        return out, out_edges, nodes_visited, edges_examined

    def bfs_path(
        self,
        start_id: str,
        goal_id: str,
        allowed: set[str] | None = None,
        edge_types: set[str] | None = None,
        max_depth: int = 8,
    ) -> tuple[list[str], list[str], int, int]:
        if not start_id or not goal_id:
            return [], [], 0, 0
        if start_id == goal_id:
            return [start_id], [], 1, 0
        prev: dict[str, tuple[str | None, str | None]] = {start_id: (None, None)}
        q = deque([(start_id, 0)])
        visited = {start_id}
        nodes_visited = 0
        edges_examined = 0
        while q:
            nid, depth = q.popleft()
            if depth >= max_depth:
                continue
            nodes_visited += 1
            for entries in (self.g.get_forward_adj(nid), self.g.get_reverse_adj(nid)):
                for eid, nbr, _ in entries:
                    edges_examined += 1
                    edge = self.g.get_edge(eid) or {}
                    if edge_types and edge.get("type") not in edge_types:
                        continue
                    if allowed is not None and nbr not in allowed and nbr != goal_id:
                        continue
                    if nbr in visited:
                        continue
                    visited.add(nbr)
                    prev[nbr] = (nid, eid)
                    if nbr == goal_id:
                        path_nodes = [goal_id]
                        path_edges = []
                        cur = goal_id
                        while prev[cur][0] is not None:
                            parent, peid = prev[cur]
                            path_edges.append(peid)
                            path_nodes.append(parent)
                            cur = parent
                        path_nodes.reverse()
                        path_edges.reverse()
                        return path_nodes, path_edges, nodes_visited, edges_examined
                    q.append((nbr, depth + 1))
        return [], [], nodes_visited, edges_examined
