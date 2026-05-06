"""
algo_comparison.py
==================
Algorithm-vs-algorithm comparison layer for the 40-query / 8-algorithm
Enron graph engine evaluation pipeline.

Design
------
Every time two algorithms (A, B) are evaluated against the same query and the
same ground truth, this module computes the five mandatory comparison outputs
defined by the evaluation spec:

  1. Delta latency        — p50 and p95 across N repeated runs (signed:
                            negative means A is slower than B)
  2. Delta recall         — recall_A - recall_B (positive = A is more correct)
  3. Per-metric winner    — which algorithm wins each metric independently
                            (never collapsed into a single winner score)
  4. Stability difference — stddev_A - stddev_B for recall and NDCG across
                            STABILITY_RUNS repeated identical queries
  5. Jaccard set overlap  — overlap between the returned sets of A and B on
                            the same query (tells you whether they find
                            different subgraphs or just reorder the same set)

Additional outputs
------------------
  • Tradeoff pair detection — when A has higher recall (delta_recall > 0) AND A
    is slower (delta_p50 > 0, meaning B is faster) simultaneously, the result is
    flagged as an explicit tradeoff pair so the caller can surface it to the user
    rather than hiding it in raw numbers.  Sign convention: delta_recall =
    recall_a - recall_b; delta_p50 = lat_b.p50 - lat_a.p50 (positive = A slower).
  • Partial Kendall τ — for unequal-length ranked lists (handles cases where
    one algorithm returns fewer than K results without inflating the score by
    truncating ground truth).

Entry point
-----------
    comparator = AlgoComparator(engine)
    report = comparator.compare_pair(result_a, result_b, ground_truth, family)

    # After collecting results across many runs:
    stability = comparator.stability_report(family, query_id)

Constants
---------
STABILITY_RUNS  : int  — number of repeated identical queries for stddev (10)
MIN_SPEARMAN_N  : int  — minimum pairs for Spearman ρ to be meaningful (10)
"""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from algo_base import AlgoResult, GraphHelpers
from normalization_config import (
    FAMILY_K,
    IS_RANKED_BY_ALGO,
    MIN_SPEARMAN_N,
    RANKED_FAMILIES,
    STABILITY_RUNS,
)

logger = logging.getLogger(__name__)


# ── Result containers ─────────────────────────────────────────────────────────

@dataclass
class LatencyStats:
    """p50 and p95 latency for a single algorithm across repeated runs."""
    algo: str
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    samples: list[float] = field(default_factory=list)

    @classmethod
    def from_samples(cls, algo: str, samples: list[float]) -> "LatencyStats":
        if not samples:
            return cls(algo=algo)
        s = sorted(samples)
        p50 = _percentile(s, 50)
        p95 = _percentile(s, 95)
        return cls(algo=algo, p50_ms=round(p50, 3), p95_ms=round(p95, 3), samples=samples)


@dataclass
class MetricWinner:
    """
    Which algorithm wins a single named metric.
    Never aggregated — each metric is reported independently.
    """
    metric: str
    winner: str           # algo name of winner, or "tie"
    value_a: float = 0.0
    value_b: float = 0.0
    delta: float = 0.0    # value_a - value_b


@dataclass
class PairComparisonResult:
    """
    Full comparison output for one A-vs-B pair on one query.

    All five mandatory outputs are present. The ``tradeoff`` flag is set when
    choosing B gives lower recall *and* lower latency simultaneously — a
    genuine quality-speed tradeoff the user must decide on.
    """
    family: str
    algo_a: str
    algo_b: str
    query_id: int

    # 1. Delta latency (signed: negative = A is slower)
    delta_latency_p50_ms: float = 0.0   # latency_B_p50 - latency_A_p50
    delta_latency_p95_ms: float = 0.0   # latency_B_p95 - latency_A_p95
    latency_a: LatencyStats = field(default_factory=lambda: LatencyStats(algo=""))
    latency_b: LatencyStats = field(default_factory=lambda: LatencyStats(algo=""))

    # 2. Delta recall (positive = A is more correct)
    delta_recall: float = 0.0           # recall_a - recall_b
    recall_a: float = 0.0
    recall_b: float = 0.0

    # 3. Per-metric winner (never collapsed)
    metric_winners: list[MetricWinner] = field(default_factory=list)

    # 4. Stability difference
    stability_recall_diff: float = 0.0  # stddev_a - stddev_b  (lower stddev = more stable)
    stability_ndcg_diff: float = 0.0
    stddev_recall_a: float = 0.0
    stddev_recall_b: float = 0.0
    stddev_ndcg_a: float = 0.0
    stddev_ndcg_b: float = 0.0
    stability_runs_used: int = 0

    # 5. Jaccard set overlap (how similar are the returned sets)
    jaccard_overlap: float = 0.0

    # Tradeoff detection
    tradeoff: bool = False              # delta_recall > 0 (A better recall) AND delta_p50 > 0 (A slower)
    tradeoff_description: str = ""

    # Partial Kendall τ (for ranked families)
    kendall_tau_a: float | None = None
    kendall_tau_b: float | None = None
    kendall_tau_delta: float | None = None  # tau_a - tau_b

    # Diagnostics
    k_used: int = 0
    gt_size: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "algo_a": self.algo_a,
            "algo_b": self.algo_b,
            "query_id": self.query_id,
            "delta_latency": {
                "p50_ms": self.delta_latency_p50_ms,
                "p95_ms": self.delta_latency_p95_ms,
                "latency_a": {"p50": self.latency_a.p50_ms, "p95": self.latency_a.p95_ms},
                "latency_b": {"p50": self.latency_b.p50_ms, "p95": self.latency_b.p95_ms},
            },
            "delta_recall": self.delta_recall,
            "recall_a": self.recall_a,
            "recall_b": self.recall_b,
            "metric_winners": [
                {"metric": w.metric, "winner": w.winner,
                 "value_a": w.value_a, "value_b": w.value_b, "delta": w.delta}
                for w in self.metric_winners
            ],
            "stability": {
                "recall_diff": self.stability_recall_diff,
                "ndcg_diff": self.stability_ndcg_diff,
                "stddev_recall_a": self.stddev_recall_a,
                "stddev_recall_b": self.stddev_recall_b,
                "stddev_ndcg_a": self.stddev_ndcg_a,
                "stddev_ndcg_b": self.stddev_ndcg_b,
                "runs_used": self.stability_runs_used,
            },
            "jaccard_overlap": self.jaccard_overlap,
            "tradeoff": self.tradeoff,
            "tradeoff_description": self.tradeoff_description,
            "kendall_tau": {
                "tau_a": self.kendall_tau_a,
                "tau_b": self.kendall_tau_b,
                "delta": self.kendall_tau_delta,
            },
            "k_used": self.k_used,
            "gt_size": self.gt_size,
            "notes": self.notes,
        }


@dataclass
class StabilityRecord:
    """Accumulates repeated-run data for a (family, query_id, algo) triple."""
    algo: str
    family: str
    query_id: int
    recall_samples: list[float] = field(default_factory=list)
    ndcg_samples: list[float] = field(default_factory=list)
    latency_samples: list[float] = field(default_factory=list)

    def record(self, recall: float, ndcg: float | None, latency_ms: float) -> None:
        self.recall_samples.append(recall)
        if ndcg is not None:
            self.ndcg_samples.append(ndcg)
        self.latency_samples.append(latency_ms)

    @property
    def stddev_recall(self) -> float:
        return _safe_stddev(self.recall_samples)

    @property
    def stddev_ndcg(self) -> float:
        return _safe_stddev(self.ndcg_samples)

    @property
    def is_ready(self) -> bool:
        return len(self.recall_samples) >= STABILITY_RUNS


# ── Internal helpers ──────────────────────────────────────────────────────────

def _percentile(sorted_samples: list[float], pct: int) -> float:
    """Linear interpolation percentile on a pre-sorted list."""
    if not sorted_samples:
        return 0.0
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    idx = (pct / 100) * (len(sorted_samples) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_samples) - 1)
    frac = idx - lo
    return sorted_samples[lo] * (1 - frac) + sorted_samples[hi] * frac


def _safe_stddev(samples: list[float]) -> float:
    if len(samples) < 2:
        return 0.0
    return statistics.stdev(samples)


def _recall_at_k(pred_ids: list[str], gt_ids: list[str], k: int) -> float:
    """Recall@K with proper clipping when GT has fewer than K members."""
    effective_k = min(k, len(gt_ids))
    if effective_k == 0:
        return 0.0
    hits = len(set(pred_ids[:k]) & set(gt_ids[:effective_k]))
    return hits / effective_k


def _ndcg_at_k(
    pred_ids: list[str],
    gt_ids: list[str],
    graded_relevance: dict[str, float] | None,
    k: int,
) -> float:
    """
    NDCG@K.

    When graded_relevance is provided (from GroundTruthResult.extra), it is
    used for smooth relevance.  When it is None (unranked ground truth), NDCG
    is not meaningful and the function returns None to the caller, which must
    skip NDCG for this result.

    Binary fallback: if graded_relevance is provided but a GT item is missing
    from it, relevance is 1/(1+rank_in_gt) for items in GT, 0 otherwise.
    """
    if graded_relevance is None:
        return float("nan")   # sentinel — caller checks math.isnan()

    gt_set = set(gt_ids[:k])
    dcg = 0.0
    for i, nid in enumerate(pred_ids[:k], start=1):
        if nid in gt_set:
            rel = graded_relevance.get(nid, 1.0 / (1 + gt_ids.index(nid)) if nid in gt_ids else 0.0)
        else:
            rel = 0.0
        dcg += rel / math.log2(i + 1)

    idcg = 0.0
    for i, nid in enumerate(gt_ids[:k], start=1):
        # Fallback: 1/(1+(i-1)) = 1/i  — consistent with DCG fallback above
        rel = graded_relevance.get(nid, 1.0 / i)
        idcg += rel / math.log2(i + 1)

    return 0.0 if idcg == 0 else dcg / idcg


def _partial_kendall_tau(
    pred: list[str],
    truth: list[str],
) -> float:
    """
    Partial Kendall τ for unequal-length ranked lists.

    Standard Kendall τ only works when both lists have the same items.  When
    the algorithm returns fewer than K results, we must penalise missing items
    rather than truncating ground truth to match (which would artificially
    inflate the score).

    Algorithm
    ---------
    1. The full ground truth list is the reference ordering.
    2. Items present in pred are compared pairwise against their relative order
       in truth — standard concordant/discordant counting.
    3. Items present in truth but missing from pred count as discordant against
       every item that pred DID return ahead of where truth places the missing
       item.  This is the "penalty for missing items" that prevents truncation.
    4. The denominator is the total number of pairs in the GROUND TRUTH list
       (n*(n-1)/2), not the pred list, so a shorter pred is always penalised.

    References: Fagin et al., "Comparing Top-k Lists" (2003).
    """
    n = len(truth)
    if n < 2:
        return 1.0 if n == 1 and pred and pred[0] == truth[0] else 0.0

    truth_pos = {nid: i for i, nid in enumerate(truth)}
    pred_set = set(pred)

    concordant = 0
    discordant = 0

    # Pairs within pred — standard concordant/discordant
    pred_in_truth = [p for p in pred if p in truth_pos]
    for i in range(len(pred_in_truth)):
        for j in range(i + 1, len(pred_in_truth)):
            a, b = pred_in_truth[i], pred_in_truth[j]
            if truth_pos[a] < truth_pos[b]:
                concordant += 1
            else:
                discordant += 1

    # Penalty for items in truth that pred missed
    missing = [t for t in truth if t not in pred_set]
    for m in missing:
        m_pos = truth_pos[m]
        # m should have appeared before all items in pred that truth places after m
        # → for each pred item placed after m in truth: concordant (pred correctly skipped m)
        # → for each pred item placed before m in truth: discordant (pred returned it instead)
        for p in pred_in_truth:
            if truth_pos[p] < m_pos:
                discordant += 1   # pred returned p before the position m should occupy
            else:
                concordant += 1

    total = n * (n - 1) // 2
    if total == 0:
        return 0.0
    return (concordant - discordant) / total


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _winner(name_a: str, name_b: str, val_a: float, val_b: float, metric: str, higher_is_better: bool = True) -> MetricWinner:
    delta = val_a - val_b
    if abs(delta) < 1e-9:
        winner = "tie"
    elif (delta > 0) == higher_is_better:
        winner = name_a
    else:
        winner = name_b
    return MetricWinner(metric=metric, winner=winner, value_a=round(val_a, 6), value_b=round(val_b, 6), delta=round(delta, 6))


# ── Main comparator ───────────────────────────────────────────────────────────

class AlgoComparator(GraphHelpers):
    """
    Computes all five comparison outputs for every A-vs-B pair.

    Usage
    -----
        comparator = AlgoComparator(engine)

        # Called once per query execution:
        report = comparator.compare_pair(
            result_a=run.primary_result,
            result_b=run.secondary_result,
            ground_truth_ids=gt.ids,
            family=family,
            query_id=params.get("query_id", 0),
            graded_relevance=gt.extra.get("graded_relevance"),  # Annoy only
        )

        # After STABILITY_RUNS calls for the same (family, query_id) pair,
        # stability metrics are computed automatically.
    """

    def __init__(self, engine):
        super().__init__(engine)
        # Keyed by (family, query_id, algo_name)
        self._stability: dict[tuple[str, int, str], StabilityRecord] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def compare_pair(
        self,
        result_a: AlgoResult,
        result_b: AlgoResult,
        ground_truth_ids: list[str],
        family: str,
        query_id: int = 0,
        graded_relevance: dict[str, float] | None = None,
    ) -> PairComparisonResult:
        """
        Compute all five comparison outputs for one A-vs-B pair.

        Parameters
        ----------
        result_a, result_b
            AlgoResult objects from the algorithm runner (both must have been
            executed against the same query and the same graph state).
        ground_truth_ids
            Ordered list of ground-truth IDs from GroundTruthRegistry.solve().
        family
            One of "hnsw", "scann", "lsh", "annoy".
        query_id
            Q-number (1–40) for stability tracking.
        graded_relevance
            Optional dict {node_id: relevance_float} from GroundTruthResult.
            Required for NDCG; when None, NDCG is skipped for both algos.
        """
        k = FAMILY_K.get(family, 10)
        gt_ids = ground_truth_ids
        gt_size = len(gt_ids)
        k_used = min(k, gt_size) if gt_size > 0 else k

        pred_a = result_a.result_ids
        pred_b = result_b.result_ids
        algo_a = result_a.algo
        algo_b = result_b.algo
        notes: list[str] = []

        # ── 2. Recall ─────────────────────────────────────────────────────────
        recall_a = _recall_at_k(pred_a, gt_ids, k)
        recall_b = _recall_at_k(pred_b, gt_ids, k)
        delta_recall = round(recall_a - recall_b, 6)

        # ── NDCG (graded relevance required + ranked output required) ──────────
        # Two independent gates:
        #   1. graded_relevance must be provided (annoy family only).
        #   2. Each result must have is_ranked=True — imputing a ranking for an
        #      unranked output contaminates the metric (design doc §3).
        _a_ranked = getattr(result_a, 'is_ranked', False)
        _b_ranked = getattr(result_b, 'is_ranked', False)

        ndcg_raw_a = _ndcg_at_k(pred_a, gt_ids, graded_relevance, k) if _a_ranked else float('nan')
        ndcg_raw_b = _ndcg_at_k(pred_b, gt_ids, graded_relevance, k) if _b_ranked else float('nan')
        ndcg_a = None if math.isnan(ndcg_raw_a) else ndcg_raw_a
        ndcg_b = None if math.isnan(ndcg_raw_b) else ndcg_raw_b
        if ndcg_a is None:
            reason = 'is_ranked=False' if not _a_ranked else 'no graded_relevance'
            notes.append(f"NDCG skipped for {algo_a}: {reason}")
        if ndcg_b is None:
            reason = 'is_ranked=False' if not _b_ranked else 'no graded_relevance'
            notes.append(f"NDCG skipped for {algo_b}: {reason}")

        # ── Partial Kendall τ (ranked families only) ──────────────────────────
        # RANKED_FAMILIES from normalization_config — never define locally.
        # Also gate per-result on is_ranked: if a new unranked variant is added
        # to a ranked family, we must not compute τ on it.
        tau_a: float | None = None
        tau_b: float | None = None
        tau_delta: float | None = None
        _a_supports_tau = family in RANKED_FAMILIES and getattr(result_a, 'is_ranked', False)
        _b_supports_tau = family in RANKED_FAMILIES and getattr(result_b, 'is_ranked', False)
        if gt_ids:
            if _a_supports_tau:
                tau_a = round(_partial_kendall_tau(pred_a, gt_ids), 6)
            else:
                notes.append(f"Kendall τ skipped for {algo_a}: is_ranked=False or family not in RANKED_FAMILIES")
            if _b_supports_tau:
                tau_b = round(_partial_kendall_tau(pred_b, gt_ids), 6)
            else:
                notes.append(f"Kendall τ skipped for {algo_b}: is_ranked=False or family not in RANKED_FAMILIES")
            if tau_a is not None and tau_b is not None:
                tau_delta = round(tau_a - tau_b, 6)

        # ── 5. Jaccard set overlap ────────────────────────────────────────────
        set_a = set(pred_a[:k])
        set_b = set(pred_b[:k])
        jaccard = round(_jaccard(set_a, set_b), 6)

        if jaccard >= 0.95:
            notes.append(
                f"High overlap ({jaccard:.3f}): algorithms find essentially the same "
                "subgraph — choice is a pure latency decision."
            )
        elif jaccard <= 0.40:
            notes.append(
                f"Low overlap ({jaccard:.3f}): algorithms find DIFFERENT parts of the "
                "graph — this is an algorithm selection problem, not a tuning problem."
            )

        # ── 1. Latency ────────────────────────────────────────────────────────
        # Single-run latency (stability tracking adds more samples over time)
        lat_a = LatencyStats.from_samples(algo_a, [result_a.time_ms])
        lat_b = LatencyStats.from_samples(algo_b, [result_b.time_ms])

        # If stability window is ready, use multi-run p50/p95
        rec_a = self._get_stability(family, query_id, algo_a)
        rec_b = self._get_stability(family, query_id, algo_b)
        rec_a.record(recall=recall_a, ndcg=ndcg_a, latency_ms=result_a.time_ms)
        rec_b.record(recall=recall_b, ndcg=ndcg_b, latency_ms=result_b.time_ms)

        if rec_a.is_ready and rec_b.is_ready:
            lat_a = LatencyStats.from_samples(algo_a, rec_a.latency_samples)
            lat_b = LatencyStats.from_samples(algo_b, rec_b.latency_samples)

        delta_p50 = round(lat_b.p50_ms - lat_a.p50_ms, 3)   # negative = A is slower
        delta_p95 = round(lat_b.p95_ms - lat_a.p95_ms, 3)

        # ── 3. Per-metric winners (independent — never aggregated) ────────────
        metric_winners: list[MetricWinner] = []

        metric_winners.append(_winner(algo_a, algo_b, recall_a, recall_b, "recall_at_k"))
        metric_winners.append(_winner(algo_a, algo_b, lat_a.p50_ms, lat_b.p50_ms, "latency_p50_ms", higher_is_better=False))
        metric_winners.append(_winner(algo_a, algo_b, lat_a.p95_ms, lat_b.p95_ms, "latency_p95_ms", higher_is_better=False))

        if ndcg_a is not None and ndcg_b is not None:
            metric_winners.append(_winner(algo_a, algo_b, ndcg_a, ndcg_b, "ndcg_at_k"))

        if tau_a is not None and tau_b is not None:
            metric_winners.append(_winner(algo_a, algo_b, tau_a, tau_b, "kendall_tau"))

        metric_winners.append(_winner(
            algo_a, algo_b,
            result_a.nodes_visited, result_b.nodes_visited,
            "nodes_visited", higher_is_better=False,
        ))
        metric_winners.append(_winner(
            algo_a, algo_b,
            result_a.edges_examined, result_b.edges_examined,
            "edges_examined", higher_is_better=False,
        ))

        # ── 4. Stability ──────────────────────────────────────────────────────
        runs_used = 0
        stddev_recall_a = stddev_recall_b = 0.0
        stddev_ndcg_a = stddev_ndcg_b = 0.0
        stability_recall_diff = stability_ndcg_diff = 0.0

        if rec_a.is_ready and rec_b.is_ready:
            # Use actual sample count — may exceed STABILITY_RUNS if more runs
            # have been collected beyond the minimum window.
            runs_used = len(rec_a.latency_samples)
            stddev_recall_a = round(rec_a.stddev_recall, 6)
            stddev_recall_b = round(rec_b.stddev_recall, 6)
            stddev_ndcg_a   = round(rec_a.stddev_ndcg, 6)
            stddev_ndcg_b   = round(rec_b.stddev_ndcg, 6)
            stability_recall_diff = round(stddev_recall_a - stddev_recall_b, 6)
            stability_ndcg_diff   = round(stddev_ndcg_a - stddev_ndcg_b, 6)

            metric_winners.append(_winner(
                algo_a, algo_b,
                stddev_recall_a, stddev_recall_b,
                "stability_recall_stddev", higher_is_better=False,
            ))
            if stddev_ndcg_a > 0 or stddev_ndcg_b > 0:
                metric_winners.append(_winner(
                    algo_a, algo_b,
                    stddev_ndcg_a, stddev_ndcg_b,
                    "stability_ndcg_stddev", higher_is_better=False,
                ))
        else:
            remaining = STABILITY_RUNS - len(rec_a.recall_samples)
            notes.append(
                f"Stability: {len(rec_a.recall_samples)}/{STABILITY_RUNS} runs collected "
                f"({remaining} more needed for stddev)."
            )

        # ── Tradeoff detection ────────────────────────────────────────────────
        # delta_recall < 0 means B is more correct than A
        # delta_latency_p50 < 0 means A is slower than B (B is faster)
        # Together: choosing B gives *better* recall AND *better* latency → not a tradeoff
        # We flag: delta_recall < 0 AND delta_p50 > 0 →
        #   A has higher recall but B is faster: genuine quality-speed tradeoff
        tradeoff = (delta_recall > 0) and (delta_p50 > 0)
        tradeoff_desc = ""
        if tradeoff:
            tradeoff_desc = (
                f"TRADEOFF: {algo_a} has higher recall "
                f"(Δ={delta_recall:+.4f}) but {algo_b} is faster "
                f"(Δp50={delta_p50:+.1f}ms, Δp95={delta_p95:+.1f}ms). "
                "User must decide whether recall gain justifies latency cost."
            )
            notes.append(tradeoff_desc)
            logger.info(
                "Tradeoff detected [%s q%d]: %s vs %s recall_delta=%+.4f lat_delta_p50=%+.1f",
                family, query_id, algo_a, algo_b, delta_recall, delta_p50,
            )

        # ── Assemble report ───────────────────────────────────────────────────
        return PairComparisonResult(
            family=family,
            algo_a=algo_a,
            algo_b=algo_b,
            query_id=query_id,
            delta_latency_p50_ms=delta_p50,
            delta_latency_p95_ms=delta_p95,
            latency_a=lat_a,
            latency_b=lat_b,
            delta_recall=delta_recall,
            recall_a=round(recall_a, 6),
            recall_b=round(recall_b, 6),
            metric_winners=metric_winners,
            stability_recall_diff=stability_recall_diff,
            stability_ndcg_diff=stability_ndcg_diff,
            stddev_recall_a=stddev_recall_a,
            stddev_recall_b=stddev_recall_b,
            stddev_ndcg_a=stddev_ndcg_a,
            stddev_ndcg_b=stddev_ndcg_b,
            stability_runs_used=runs_used,
            jaccard_overlap=jaccard,
            tradeoff=tradeoff,
            tradeoff_description=tradeoff_desc,
            kendall_tau_a=tau_a,
            kendall_tau_b=tau_b,
            kendall_tau_delta=tau_delta,
            k_used=k_used,
            gt_size=gt_size,
            notes=notes,
        )

    def stability_report(self, family: str, query_id: int) -> dict[str, Any]:
        """
        Return full stability data for all algos seen for a (family, query_id)
        pair.  Call after at least STABILITY_RUNS executions.

        Returns a dict keyed by algo name.
        """
        prefix = (family, query_id)
        report = {}
        for (fam, qid, algo), rec in self._stability.items():
            if (fam, qid) != prefix:
                continue
            report[algo] = {
                "runs_collected": len(rec.recall_samples),
                "recall": {
                    "mean": round(statistics.mean(rec.recall_samples), 6) if rec.recall_samples else 0.0,
                    "stddev": round(rec.stddev_recall, 6),
                    "min": round(min(rec.recall_samples), 6) if rec.recall_samples else 0.0,
                    "max": round(max(rec.recall_samples), 6) if rec.recall_samples else 0.0,
                    "samples": [round(v, 6) for v in rec.recall_samples],
                },
                "ndcg": {
                    "mean": round(statistics.mean(rec.ndcg_samples), 6) if rec.ndcg_samples else None,
                    "stddev": round(rec.stddev_ndcg, 6) if rec.ndcg_samples else None,
                },
                "latency_ms": {
                    "p50": round(_percentile(sorted(rec.latency_samples), 50), 3),
                    "p95": round(_percentile(sorted(rec.latency_samples), 95), 3),
                    "samples": [round(v, 3) for v in rec.latency_samples],
                },
                "is_ready": rec.is_ready,
            }
        return report

    def reset_stability(self, family: str | None = None, query_id: int | None = None) -> None:
        """
        Clear stability history.  Useful between evaluation runs.

        If family and query_id are both None, clears everything.
        """
        keys_to_delete = [
            k for k in self._stability
            if (family is None or k[0] == family)
            and (query_id is None or k[1] == query_id)
        ]
        for k in keys_to_delete:
            del self._stability[k]

    def summarise_tradeoffs(self, reports: list[PairComparisonResult]) -> list[dict[str, Any]]:
        """
        Extract all tradeoff pairs from a list of comparison reports and return
        them as a structured list suitable for surfacing in a UI or log.

        A tradeoff pair is not just two numbers — it is a decision the user
        must make.  This method groups tradeoffs by family and query_id so
        the caller can present them coherently.
        """
        tradeoffs = [r for r in reports if r.tradeoff]
        result = []
        for r in tradeoffs:
            # Derive labels from sign rather than assuming positional A/B roles.
            # delta_recall = recall_a - recall_b (positive → A has higher recall)
            # delta_p50 = lat_b_p50 - lat_a_p50 (positive → A is slower, B is faster)
            algo_higher_recall = r.algo_a if r.delta_recall >= 0 else r.algo_b
            algo_lower_latency = r.algo_b if r.delta_latency_p50_ms >= 0 else r.algo_a
            result.append({
                "family": r.family,
                "query_id": r.query_id,
                "algo_higher_recall": algo_higher_recall,
                "algo_lower_latency": algo_lower_latency,
                "recall_gain": abs(r.delta_recall),
                "latency_cost_p50_ms": abs(r.delta_latency_p50_ms),
                "latency_cost_p95_ms": abs(r.delta_latency_p95_ms),
                "description": r.tradeoff_description,
            })
        return result

    # ── Internal ──────────────────────────────────────────────────────────────

    def _get_stability(self, family: str, query_id: int, algo: str) -> StabilityRecord:
        key = (family, query_id, algo)
        if key not in self._stability:
            self._stability[key] = StabilityRecord(algo=algo, family=family, query_id=query_id)
        return self._stability[key]


# ── Module-level singleton ────────────────────────────────────────────────────

_comparator: AlgoComparator | None = None


def get_comparator() -> AlgoComparator:
    """
    Return the module-level AlgoComparator singleton.

    The comparator holds stability state across calls — it must not be
    re-created between queries within an evaluation run.
    """
    global _comparator
    if _comparator is None:
        from graph_engine import get_engine
        _comparator = AlgoComparator(get_engine())
    return _comparator
