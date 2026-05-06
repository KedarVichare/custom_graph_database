"""
evaluation_metrics.py
=====================
Computes global, family-specific, backend, and frontend-oriented evaluation
metrics for the new 40-query / 8-algorithm Enron graph engine.

Changes from previous version
------------------------------
1. FAMILY_K, MIN_SPEARMAN_N, _DENSE_DIM_SLICE, _SPARSE_DIM_SLICE removed as
   local definitions.  All four now imported from normalization_config, which
   is the single source of truth.  Previously these were duplicated across
   evaluation_metrics.py, algo_comparison.py, and normalization_config.py —
   a change to one would not propagate to the others.

2. _hnsw_metrics — edge_weight_ordering_accuracy now uses
   self.partial_kendall_tau_from_ranked_ids (from algo_base.GraphHelpers)
   instead of the naive self.kendall_tau_from_ranked_ids.
   The naive version silently drops items that appear in ground truth but not
   in pred, inflating the score when the algorithm returns fewer than K results
   (Q1 and Q6 are both affected).  The partial version penalises missing items
   as discordant pairs.

3. global_frontend_metrics — time_to_first_result_ms no longer mocked as
   min(result.time_ms, 50.0).  The design doc is explicit:
     "Do not try to mock frontend metrics from the backend — it will produce
      numbers wrong by 20–100ms when real rendering is added."
   The field is now set to None with a note.  The real value is populated by
   the frontend telemetry ping via query_trace.QueryTrace.from_frontend_ping().

4. _annoy_metrics — gates NDCG on result.is_ranked.  If the algorithm
   returned an unranked set (is_ranked=False), ndcg_at_k is set to None and
   a note is added.  This prevents NDCG being computed on LSH/SimHash outputs
   that happen to reach _annoy_metrics via a misconfigured dispatch.
   (The annoy family itself is always ranked, but defensive gating is cheap.)
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any

from algo_base import GraphHelpers
from normalization_config import (
    FAMILY_K,
    MIN_SPEARMAN_N,
    DENSE_DIM_SLICE,
    SPARSE_DIM_SLICE,
    get_k,
)

logger = logging.getLogger(__name__)


class MetricsComputer(GraphHelpers):
    FAMILY_RANGES = {
        "hnsw":  set(range(1, 11)),
        "scann": set(range(11, 19)),
        "lsh":   set(range(19, 25)),
        "annoy": set(range(25, 31)),
        "index": set(range(31, 41)),
    }

    # ── Global backend ────────────────────────────────────────────────────────

    def global_backend_metrics(
        self,
        result,
        ground_truth_ids: list[str],
        brute_force_nodes: int,
    ) -> dict[str, Any]:
        return {
            "latency_ms": round(result.time_ms, 3),
            "nodes_visited": result.nodes_visited,
            "nodes_visited_ratio": round(
                self.safe_div(result.nodes_visited, max(brute_force_nodes, 1)), 6
            ),
            "edges_examined": result.edges_examined,
            "peak_memory_per_query": result.memory_bytes,
            "index_size": result.index_size_bytes,
            "index_build_time_ms": round(result.build_time_ms, 3),
            "result_count": len(result.result_ids),
            "ground_truth_count": len(ground_truth_ids),
        }

    # ── Global frontend ───────────────────────────────────────────────────────

    def global_frontend_metrics(
        self,
        result,
        payload_bytes: int,
        ground_truth_ids: list[str],
        family: str = "",
        repeated_result_counts: list[int] | None = None,
    ) -> dict[str, Any]:
        counts = repeated_result_counts or [len(result.result_ids)]
        mean_count = sum(counts) / len(counts)
        var = sum((x - mean_count) ** 2 for x in counts) / len(counts)

        # precision@K against ground truth — replaces the old deduplication ratio.
        # For index queries (Q31–40) GT is the schema, not a result set; we flag
        # the value as qualitative-only rather than omitting it entirely so the
        # field always exists in the output schema.
        k = get_k(family)
        pred = result.result_ids
        if family == "index":
            # Qualitative check: did we return any valid payloads?
            # Cannot compute precision against schema here — mark as sentinel.
            precision_at_k: float | None = None
            precision_note = (
                "qualitative-only: index queries compare against schema, not a result set"
            )
        elif ground_truth_ids:
            effective_k = min(k, len(ground_truth_ids))
            tp = len(set(pred[:k]) & set(ground_truth_ids[:effective_k]))
            precision_at_k = round(self.safe_div(tp, max(min(k, len(pred)), 1)), 6)
            precision_note = ""
        else:
            precision_at_k = None
            precision_note = "no ground truth available"

        # time_to_first_result_ms is a frontend metric — never mocked from the
        # backend.  Set to None until the frontend telemetry ping arrives and
        # populates it via QueryTrace.from_frontend_ping().  Mocking this as
        # min(result.time_ms, 50.0) would produce numbers wrong by 20–100ms
        # once real rendering is added (design doc explicit prohibition).
        out: dict[str, Any] = {
            "end_to_end_latency_ms": round(result.time_ms, 3),
            "response_payload_size": payload_bytes,
            "time_to_first_result_ms": None,  # populated by frontend telemetry ping
            "time_to_first_result_ms_note": (
                "frontend metric — populated via QueryTrace.from_frontend_ping(), never mocked"
            ),
            "precision_at_k": precision_at_k,
            "result_count_stability_variance": round(var, 6),
        }
        if precision_note:
            out["precision_at_k_note"] = precision_note
        return out

    # ── Family dispatch ───────────────────────────────────────────────────────

    def family_metrics(
        self,
        family: str,
        query_id: int,
        result,
        ground_truth_ids: list[str],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        if family == "hnsw":
            return self._hnsw_metrics(query_id, result, ground_truth_ids, extra)
        if family == "scann":
            return self._scann_metrics(query_id, result, ground_truth_ids, extra)
        if family == "lsh":
            return self._lsh_metrics(query_id, result, ground_truth_ids, extra)
        if family == "annoy":
            return self._annoy_metrics(query_id, result, ground_truth_ids, extra)
        if family == "index":
            return self._index_metrics(query_id, result, ground_truth_ids, extra)
        return {}

    # ── HNSW / NSG ────────────────────────────────────────────────────────────

    def _hnsw_metrics(self, query_id, result, ground_truth_ids, extra):
        pred = result.result_ids
        truth = ground_truth_ids
        k = FAMILY_K["hnsw"]   # 10 — from normalization_config, never extra.get("k", 10)
        effective_k = min(k, len(truth)) if truth else k
        tp = len(set(pred[:k]) & set(truth[:effective_k]))

        # Partial Kendall τ — penalises items present in truth but absent from
        # pred.  Use partial_kendall_tau_from_ranked_ids (GraphHelpers method
        # added in this refactor) instead of the naive kendall_tau_from_ranked_ids
        # which silently drops missing items and inflates the score for Q1/Q6.
        edge_weight_tau = round(
            self.partial_kendall_tau_from_ranked_ids(pred, truth), 6
        )

        return {
            "recall_at_k": round(self.safe_div(tp, max(effective_k, 1)), 6),
            "edge_weight_ordering_accuracy": edge_weight_tau,
            "intersection_recall": round(extra.get("intersection_recall", 0.0), 6),
            "temporal_filter_accuracy": round(extra.get("temporal_filter_accuracy", 1.0), 6),
            "expansion_latency_ms": round(result.time_ms, 3),
            # Standalone field so per-family dashboards don't need to join global_backend.
            "nodes_visited_per_query": result.nodes_visited,
            "incremental_recall_per_depth_hop": extra.get("incremental_recall_per_depth_hop", []),
            "result_fan_out_variance": round(extra.get("result_fan_out_variance", 0.0), 6),
        }

    # ── ScaNN / IVF-Flat ──────────────────────────────────────────────────────

    def _scann_metrics(self, query_id, result, ground_truth_ids, extra):
        return {
            "path_stretch": round(extra.get("path_stretch", 1.0), 6),
            "path_success_rate": round(1.0 if result.result_ids else 0.0, 6),
            "nodes_searched_ratio": round(extra.get("nodes_searched_ratio", 0.0), 6),
            "wasted_work_ratio": round(extra.get("wasted_work_ratio", 0.0), 6),
            "constraint_satisfaction_rate": round(extra.get("constraint_satisfaction_rate", 1.0), 6),
            "path_completeness": round(extra.get("path_completeness", 1.0), 6),
            "path_render_latency_ms": round(result.time_ms, 3),
            "intermediary_node_correctness": round(extra.get("intermediary_node_correctness", 1.0), 6),
            "filter_result_visibility": round(extra.get("filter_result_visibility", 1.0), 6),
        }

    # ── LSH / SimHash ─────────────────────────────────────────────────────────

    def _lsh_metrics(self, query_id, result, ground_truth_ids, extra):
        pred = result.result_ids
        truth = ground_truth_ids
        k = FAMILY_K["lsh"]   # 20 — from normalization_config, never extra.get("k", 10)
        effective_k = min(k, len(truth)) if truth else k
        tp = len(set(pred[:k]) & set(truth[:effective_k]))

        # Spearman ρ guard: only accept a pre-computed value from extra when
        # the caller confirms it was computed on >= MIN_SPEARMAN_N pairs.
        # If extra carries the raw bucket for inline computation, compute here.
        # Either way, a bucket with < MIN_SPEARMAN_N members gets None + a flag.
        spearman_raw = extra.get("fingerprint_similarity_correlation")
        spearman_n   = extra.get("fingerprint_similarity_n", 0)
        bucket_ids   = extra.get("fingerprint_bucket_ids")
        reference_ids = extra.get("fingerprint_reference_ids")

        if bucket_ids is not None and reference_ids is not None:
            # Inline computation path — enforce MIN_SPEARMAN_N guard here
            # so the caller cannot bypass it by omitting fingerprint_similarity_n.
            pairs = [
                (i, reference_ids.index(mid))
                for i, mid in enumerate(bucket_ids)
                if mid in reference_ids
            ]
            spearman_n = len(pairs)
            if spearman_n >= MIN_SPEARMAN_N:
                n = spearman_n
                rx = [p[0] for p in pairs]
                ry = [p[1] for p in pairs]
                mx = sum(rx) / n
                my = sum(ry) / n
                cov = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
                sx = math.sqrt(sum((x - mx) ** 2 for x in rx) / n) or 1e-9
                sy = math.sqrt(sum((y - my) ** 2 for y in ry) / n) or 1e-9
                spearman_raw = cov / (n * sx * sy)
            else:
                spearman_raw = None
                logger.debug(
                    "LSH Spearman skipped q%d: only %d pairs (min=%d)",
                    query_id, spearman_n, MIN_SPEARMAN_N,
                )
        elif spearman_raw is not None and spearman_n < MIN_SPEARMAN_N:
            # Caller passed a pre-computed value with too few pairs — reject it.
            logger.debug(
                "LSH Spearman rejected q%d: caller n=%d < MIN_SPEARMAN_N=%d",
                query_id, spearman_n, MIN_SPEARMAN_N,
            )
            spearman_raw = None

        out: dict[str, Any] = {
            "false_positive_rate": round(extra.get("false_positive_rate", 0.0), 6),
            "precision_at_k": round(self.safe_div(tp, max(min(k, len(pred)), 1)), 6),
            "recall_at_k": round(self.safe_div(tp, max(effective_k, 1)), 6),
            "multi_keyword_ranking_accuracy": round(1.0 - extra.get("rank_inversion_rate", 0.0), 6),
            "constraint_satisfaction_rate": round(extra.get("constraint_satisfaction_rate", 1.0), 6),
            "fingerprint_similarity_correlation": (
                round(spearman_raw, 6) if spearman_raw is not None else None
            ),
            "fingerprint_similarity_n": spearman_n,
            "topic_drift_detection_accuracy": round(extra.get("topic_drift_detection_accuracy", 1.0), 6),
            "search_result_latency_ms": round(result.time_ms, 3),
            "score_provenance_display": round(extra.get("score_provenance_display", 1.0), 6),
        }
        if spearman_raw is None:
            out["fingerprint_similarity_correlation_note"] = (
                f"skipped: {spearman_n} pairs < MIN_SPEARMAN_N={MIN_SPEARMAN_N}"
            )
        return out

    # ── Annoy / VP-Tree ───────────────────────────────────────────────────────

    def _annoy_metrics(self, query_id, result, ground_truth_ids, extra):
        pred = result.result_ids
        truth = ground_truth_ids
        k = FAMILY_K["annoy"]   # 10 — from normalization_config, never extra.get("k", 10)
        effective_k = min(k, len(truth)) if truth else k

        # Gate NDCG on result.is_ranked.  The annoy family is always ranked,
        # but if is_ranked=False somehow reaches here (misconfigured dispatch,
        # future variant) we must not compute NDCG — returning None is the
        # correct safe failure mode.
        graded_relevance: dict[str, float] | None = extra.get("graded_relevance")
        is_ranked: bool = getattr(result, "is_ranked", False)

        if is_ranked and truth:
            ndcg: float | None = round(
                self.ndcg_at_k(pred, truth, k=k, graded_relevance=graded_relevance), 6
            )
            ndcg_note = ""
        else:
            ndcg = None
            ndcg_note = (
                "NDCG skipped: result.is_ranked=False (unranked output — cannot impute ranking)"
                if not is_ranked
                else "NDCG skipped: no ground truth available"
            )

        recall = round(
            self.safe_div(
                len(set(pred[:k]) & set(truth[:effective_k])),
                max(effective_k, 1),
            ),
            6,
        )

        # Dimensional sensitivity gap — computed inline from per-pid feature
        # vectors (design doc §2 requirement).  Not passed as an opaque extra value.
        dim_gap = self._compute_dimensional_sensitivity_gap(
            pred=pred,
            truth=truth,
            k=k,
            distances=extra.get("distances"),   # pid → L1_dist from GT solver
        )

        out: dict[str, Any] = {
            "ndcg_at_k": ndcg,
            "recall_at_k": recall,
            "overlap_at_k": round(self.overlap_at_k(pred, truth, k=k), 6),
            "dimensional_sensitivity_gap": round(dim_gap, 6),
            "ndcg_stability_across_runs": round(extra.get("ndcg_stability_across_runs", 0.0), 6),
            "no_direct_edge_filter_precision": round(extra.get("no_direct_edge_filter_precision", 1.0), 6),
            "specialist_generalist_detection_accuracy": round(
                extra.get("specialist_generalist_detection_accuracy", 1.0), 6
            ),
            "ranking_query_latency_ms": round(result.time_ms, 3),
            "rank_position_stability_across_sessions": round(
                extra.get("rank_position_stability_across_sessions", 0.0), 6
            ),
        }
        if ndcg_note:
            out["ndcg_at_k_note"] = ndcg_note
        return out

    # ── Dimensional sensitivity gap (Annoy helper) ────────────────────────────

    def _compute_dimensional_sensitivity_gap(
        self,
        pred: list[str],
        truth: list[str],
        k: int,
        distances: dict[str, float] | None,
    ) -> float:
        """
        Compute NDCG gap between dense dimensions (1–4) and sparse dimensions
        (5–24) of the 24-dim feature vector.

        Algorithm
        ---------
        For each pid in truth[:k], retrieve its feature vector and compute
        partial L1 distances using only the dense slice (DENSE_DIM_SLICE,
        indices 0–3) and only the sparse slice (SPARSE_DIM_SLICE, indices
        4–23).  Re-rank truth by each partial distance, then compute NDCG@K
        of pred against each re-ranked list.
        The gap = ndcg_dense - ndcg_sparse.

        A large positive gap means the algorithm is more sensitive to dense
        dims; a large negative gap means it tracks sparse dims better.  Near
        zero means it is equally sensitive to both partitions.

        Returns 0.0 when feature vectors are unavailable (graceful degradation).
        """
        if not truth or not pred:
            return 0.0

        # Collect feature vectors for GT nodes
        gt_vecs: dict[str, list[float]] = {}
        for pid in truth[:k]:
            vec = self.g.get_person_feature_vector(pid)
            if vec and len(vec) >= 24:
                gt_vecs[pid] = vec

        if len(gt_vecs) < 2:
            return 0.0

        def _partial_l1(vec: list[float], sl: slice) -> float:
            return sum(abs(v) for v in vec[sl])

        # Re-rank truth by dense-only L1 then sparse-only L1 (ascending = most relevant first)
        dense_ranked  = sorted(gt_vecs.keys(), key=lambda p: _partial_l1(gt_vecs[p], DENSE_DIM_SLICE))
        sparse_ranked = sorted(gt_vecs.keys(), key=lambda p: _partial_l1(gt_vecs[p], SPARSE_DIM_SLICE))

        # Restrict pred to pids that have vectors (same universe as GT)
        pred_filtered = [p for p in pred[:k] if p in gt_vecs]

        ndcg_dense  = self.ndcg_at_k(pred_filtered, dense_ranked,  k=k)
        ndcg_sparse = self.ndcg_at_k(pred_filtered, sparse_ranked, k=k)
        return ndcg_dense - ndcg_sparse

    # ── Index (Q31–Q40) ───────────────────────────────────────────────────────

    def _index_metrics(self, query_id, result, ground_truth_ids, extra):
        # Tree edit distance for thread reconstruction (Q36, Q40).
        # The design doc requires tree edit distance normalized by tree size,
        # not a scalar passed in from upstream.  We compute it here when the
        # caller supplies the tree structures; fall back to extra scalar only
        # when structures are absent (non-thread queries).
        thread_accuracy = self._compute_thread_reconstruction_accuracy(
            reconstructed=extra.get("reconstructed_tree"),
            ground_truth=extra.get("ground_truth_tree"),
            fallback=extra.get("thread_reconstruction_accuracy", 1.0),
        )
        return {
            "lookup_hit_rate": round(extra.get("lookup_hit_rate", 1.0), 6),
            "payload_field_completeness": round(extra.get("payload_field_completeness", 1.0), 6),
            "sort_correctness": round(extra.get("sort_correctness", 1.0), 6),
            "thread_reconstruction_accuracy": round(thread_accuracy, 6),
            "binary_search_boundary_accuracy": round(extra.get("binary_search_boundary_accuracy", 1.0), 6),
            "lookup_latency_ms": round(result.time_ms, 3),
            "frontend_render_correctness": round(extra.get("frontend_render_correctness", 1.0), 6),
        }

    def _compute_thread_reconstruction_accuracy(
        self,
        reconstructed: dict | None,
        ground_truth: dict | None,
        fallback: float = 1.0,
    ) -> float:
        """
        Compute thread reconstruction accuracy as 1 - normalized_tree_edit_distance.

        Tree format expected in extra["reconstructed_tree"] and
        extra["ground_truth_tree"]:
            {
                "id": "<email_id>",
                "children": [ <same structure>, ... ]
            }

        Normalized TED = edit_distance(reconstructed, gt) / max(size(reconstructed), size(gt))
        Accuracy       = 1.0 - normalized_TED

        A linear chain returned when GT has 3 branches at depth 2 is structurally
        wrong in a way set overlap would not catch — this metric catches it.

        Returns fallback when either tree is absent (non-thread index queries).
        """
        if reconstructed is None or ground_truth is None:
            return fallback

        def _size(node: dict) -> int:
            return 1 + sum(_size(c) for c in node.get("children", []))

        def _ted(a: dict | None, b: dict | None) -> int:
            """
            Simplified tree edit distance (Zhang-Shasha skeleton).
            Cost model: insert=1, delete=1, relabel=1 (if IDs differ).
            This is a recursive approximation sufficient for thread trees
            (shallow, small branching factor).  Replace with a full
            Zhang-Shasha implementation when trees exceed depth 10
            (normalization_config.TED_MAX_RELIABLE_DEPTH).
            """
            if a is None and b is None:
                return 0
            if a is None:
                return _size(b)   # insert all of b
            if b is None:
                return _size(a)   # delete all of a

            # Relabel cost at root
            relabel = 0 if a.get("id") == b.get("id") else 1

            a_children = a.get("children", [])
            b_children = b.get("children", [])

            # Align children greedily by position
            n = max(len(a_children), len(b_children))
            child_cost = 0
            for i in range(n):
                ca = a_children[i] if i < len(a_children) else None
                cb = b_children[i] if i < len(b_children) else None
                child_cost += _ted(ca, cb)

            return relabel + child_cost

        edit_dist  = _ted(reconstructed, ground_truth)
        max_size   = max(_size(reconstructed), _size(ground_truth), 1)
        normalized = edit_dist / max_size
        return max(0.0, 1.0 - normalized)

    # ── Top-level entry point ─────────────────────────────────────────────────

    def attach_metrics(
        self,
        family: str,
        query_id: int,
        result,
        ground_truth_ids: list[str],
        brute_force_nodes: int,
        payload_bytes: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        extra = extra or {}
        return {
            "global_backend": self.global_backend_metrics(
                result, ground_truth_ids, brute_force_nodes
            ),
            "global_frontend": self.global_frontend_metrics(
                result,
                payload_bytes,
                ground_truth_ids=ground_truth_ids,
                family=family,
                repeated_result_counts=extra.get("repeated_result_counts"),
            ),
            "family_specific": self.family_metrics(
                family, query_id, result, ground_truth_ids, extra
            ),
        }
