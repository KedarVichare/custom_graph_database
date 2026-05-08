"""
search_algorithms.py
====================
Orchestrator for the 8-algorithm / 4-family evaluation setup.

Changes from previous version
------------------------------
1. Index persistence across restarts — pickle-based cache.

   Previously, every server restart triggered SearchAlgorithmRunner.__init__()
   to rebuild all four algorithm indexes (HNSWNSGIndex, ScaNNIVFIndex,
   LSHSimHashIndex, AnnoyVPTreeIndex) from scratch.  On a 230K-email corpus
   this can take several minutes and blocks the first query.

   The new caching layer works as follows:

   Cache location
   --------------
   A subdirectory named ``index_cache/`` is created in the same directory as
   this file.  Each cache file is named ``indexes_<key>.pkl`` where <key> is
   a 12-character hex string derived from the cache invalidation key.

   Cache invalidation key
   ----------------------
   The key is an MD5 hash of:
     CACHE_VERSION + ":" + mtime of graph_data/ dir + ":" + size of graph_data/ dir

   CACHE_VERSION is a module-level string constant.  Bump it manually whenever
   the index data structures change in code (e.g. a new field is added to
   HNSWNSGIndex) even if the graph data files have not changed.  This prevents
   loading a structurally incompatible pickle.

   The mtime + size component ensures the cache is automatically invalidated
   whenever the JSONL source files are regenerated (e.g. after re-running the
   preprocessing pipeline), without requiring a manual bump.

   Cache save
   ----------
   On a cache miss, all four indexes are built normally, then serialised to
   ``index_cache/indexes_<key>.pkl`` using pickle.HIGHEST_PROTOCOL.  Old cache
   files for the same GRAPH_DIR are deleted at this point to prevent
   accumulation.

   Cache load
   ----------
   On a cache hit, the four indexes are deserialised from the pkl file.
   Because the GraphEngine instance is NOT pickled (it holds 150K+ nodes in
   memory and serialising it would double RAM usage), each index's ``self.g``
   attribute is re-injected from the live engine after load.  This is safe
   because all four index classes access the engine only through ``self.g``
   method calls.

   Pickle safety
   -------------
   All four index classes hold only plain Python data structures (dicts, sets,
   lists, defaultdicts) plus ``self.g``.  No locks, file handles, or thread
   objects are stored.  ``self.g`` is stripped before pickling by the custom
   __getstate__ / __setstate__ pair added to each index class — but since we
   control the pickling here (not inside the index classes), we handle it by
   temporarily replacing self.g with None, pickling, then restoring.  We do
   this at the runner level to avoid touching the index class files.

   Actually, rather than patching __getstate__ into classes we don't own in
   this file, we use a simpler approach: save and restore self.g on each index
   object directly around the pickle.dump() call.  This is safe because
   pickle.dump() is synchronous and single-threaded at this point.

2. reset_evaluation_state() now also clears the in-memory stability and clip
   log as before — no change to that method.

3. All other logic (FamilyRun, run_family, clip_rate, stability_report) is
   identical to the previous version.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Any

from graph_engine import get_engine, GRAPH_DIR
from evaluation_metrics import MetricsComputer
from hnsw_nsg import HNSWNSGIndex
from scann_ivf import ScaNNIVFIndex
from lsh_simhash import LSHSimHashIndex
from annoy_vptree import AnnoyVPTreeIndex
from ground_truth_solvers import GroundTruthRegistry, GroundTruthResult
from algo_comparison import AlgoComparator, PairComparisonResult

logger = logging.getLogger(__name__)

# ── Cache configuration ────────────────────────────────────────────────────────

# Bump this string whenever index data structures change in code but the graph
# data files have not changed.  Format: "vN" where N is a monotonic integer.
# This prevents loading a structurally incompatible pickle after a code change.
CACHE_VERSION: str = "v3"

# Cache directory: index_cache/ sibling of this file.
_CACHE_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index_cache")


def _cache_key() -> str:
    """
    Compute a 12-character hex cache invalidation key.

    The key is derived from:
      - CACHE_VERSION   : bumped manually on code changes to index structures
      - mtime of GRAPH_DIR : changes whenever JSONL files are regenerated
      - st_size of GRAPH_DIR: secondary signal for directory content changes

    If GRAPH_DIR does not exist yet (graph data not generated), returns a
    sentinel key that will never match a saved cache file.
    """
    if not os.path.isdir(GRAPH_DIR):
        logger.warning(
            "GRAPH_DIR does not exist: %s — cache disabled until data is generated.",
            GRAPH_DIR,
        )
        return "no_graph_dir"
    try:
        stat = os.stat(GRAPH_DIR)
        raw = f"{CACHE_VERSION}:{stat.st_mtime}:{stat.st_size}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]
    except OSError as exc:
        logger.warning("Cache key computation failed: %s — cache disabled.", exc)
        return "stat_error"


def _cache_path(key: str) -> str:
    """Full path of the cache file for the given key."""
    return os.path.join(_CACHE_DIR, f"indexes_{key}.pkl")


def _evict_old_cache_files(current_key: str) -> None:
    """
    Delete all cache files in _CACHE_DIR except the one for current_key.
    Called after a successful cache save to prevent accumulation.
    """
    try:
        current_filename = f"indexes_{current_key}.pkl"
        for filename in os.listdir(_CACHE_DIR):
            if filename.endswith(".pkl") and filename != current_filename:
                try:
                    os.remove(os.path.join(_CACHE_DIR, filename))
                    logger.info("Evicted stale cache file: %s", filename)
                except OSError as exc:
                    logger.warning("Could not evict cache file %s: %s", filename, exc)
    except OSError as exc:
        logger.warning("Cache eviction scan failed: %s", exc)


def _save_indexes(
    hnsw: HNSWNSGIndex,
    scann: ScaNNIVFIndex,
    lsh: LSHSimHashIndex,
    annoy: AnnoyVPTreeIndex,
    key: str,
) -> None:
    """
    Pickle the four index objects to disk, temporarily replacing self.g with
    None on each to avoid serialising the large GraphEngine.

    self.g is restored on each index object immediately after pickling so the
    objects remain fully usable in the current process after the save.

    If the save fails for any reason, a warning is logged and execution
    continues — a failed cache save is non-fatal; the indexes are still live.
    """
    os.makedirs(_CACHE_DIR, exist_ok=True)
    path = _cache_path(key)

    # Temporarily strip engine references — GraphEngine is not picklable at a
    # reasonable size.  We restore them immediately after dump().
    engines = {}
    for name, idx in [("hnsw", hnsw), ("scann", scann), ("lsh", lsh), ("annoy", annoy)]:
        engines[name] = idx.g
        idx.g = None  # type: ignore[assignment]

    try:
        with open(path, "wb") as f:
            pickle.dump(
                {"hnsw": hnsw, "scann": scann, "lsh": lsh, "annoy": annoy},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info("Index cache saved: %s", path)
        _evict_old_cache_files(key)
    except Exception as exc:
        logger.warning(
            "Index cache save failed (non-fatal — indexes are live in memory): %s", exc
        )
        # Remove a partially written file if it exists.
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
    finally:
        # Always restore engine references, even if pickling failed.
        for name, idx in [("hnsw", hnsw), ("scann", scann), ("lsh", lsh), ("annoy", annoy)]:
            idx.g = engines[name]


def _load_indexes(
    engine,
    key: str,
) -> tuple[HNSWNSGIndex, ScaNNIVFIndex, LSHSimHashIndex, AnnoyVPTreeIndex] | None:
    """
    Attempt to load the four index objects from the cache file for key.

    Returns a 4-tuple (hnsw, scann, lsh, annoy) on success, or None on any
    failure (file not found, unpickling error, wrong structure).

    After loading, the live engine is re-injected into each index's self.g
    to replace the None that was stored during _save_indexes().
    """
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            saved = pickle.load(f)

        hnsw  = saved["hnsw"]
        scann = saved["scann"]
        lsh   = saved["lsh"]
        annoy = saved["annoy"]

        # Re-inject live engine — was stripped before pickling.
        for idx in (hnsw, scann, lsh, annoy):
            idx.g = engine

        logger.info("Index cache loaded from: %s", path)
        return hnsw, scann, lsh, annoy

    except Exception as exc:
        logger.warning(
            "Index cache load failed (will rebuild): %s — %s", path, exc
        )
        # Remove a corrupt cache file so the next startup rebuilds cleanly.
        try:
            os.remove(path)
        except OSError:
            pass
        return None


# ── FamilyRun dataclass (unchanged) ───────────────────────────────────────────

@dataclass
class FamilyRun:
    """
    Full output of one ``run_family`` call.

    Fields
    ------
    family           : algorithm family name
    primary_result   : AlgoResult from the primary algorithm (e.g. HNSW)
    secondary_result : AlgoResult from the secondary algorithm (e.g. NSG)
    ground_truth     : GroundTruthResult from GroundTruthRegistry (full object)
    ground_truth_ids : convenience alias for ground_truth.ids
    comparison       : PairComparisonResult with all 5 comparison outputs
    payload_bytes    : estimated serialized payload size
    extra            : eval_extra dict from params (pass-through)
    """
    family: str
    primary_result: object
    secondary_result: object
    ground_truth: GroundTruthResult
    ground_truth_ids: list[str]
    comparison: "PairComparisonResult | None"
    payload_bytes: int
    extra: dict[str, Any] = field(default_factory=dict)


# ── SearchAlgorithmRunner ──────────────────────────────────────────────────────

class SearchAlgorithmRunner:
    """
    Orchestrates ground-truth computation, algorithm execution, per-algorithm
    metrics attachment, and A-vs-B comparison for all four families.

    The ground-truth registry (``self.gt``) is called FIRST, on the live graph,
    before either algorithm runs — guaranteeing a fair comparison.

    On construction, attempts to load the four algorithm indexes from a pickle
    cache in index_cache/.  On a cache miss (first run, or after data changes),
    builds the indexes normally and saves them to cache for subsequent restarts.
    """

    def __init__(self, engine):
        self.g = engine
        self.metrics = MetricsComputer(engine)
        self.gt = GroundTruthRegistry(engine)
        self.comparator = AlgoComparator(engine)

        # ── Index load or build ───────────────────────────────────────────────
        key = _cache_key()
        loaded = _load_indexes(engine, key) if key not in ("no_graph_dir", "stat_error") else None

        if loaded is not None:
            self.hnsw, self.scann, self.lsh, self.annoy = loaded
            logger.info(
                "[SearchAlgorithmRunner] Loaded indexes from cache (key=%s).", key
            )
        else:
            logger.info(
                "[SearchAlgorithmRunner] Building indexes from scratch (cache miss, key=%s).",
                key,
            )
            t0 = time.perf_counter()
            self.hnsw  = HNSWNSGIndex(engine)
            self.scann = ScaNNIVFIndex(engine)
            self.lsh   = LSHSimHashIndex(engine)
            self.annoy = AnnoyVPTreeIndex(engine)
            build_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "[SearchAlgorithmRunner] Indexes built in %.0fms — saving to cache.",
                build_ms,
            )
            if key not in ("no_graph_dir", "stat_error"):
                _save_indexes(self.hnsw, self.scann, self.lsh, self.annoy, key)

    def _payload_bytes(self, ids: list[str], edges: list[str]) -> int:
        return (len(ids) * 120) + (len(edges) * 80)

    def run_family(self, family: str, params: dict) -> FamilyRun:
        """
        Execute both algorithms for ``family``, compute live ground truth via
        the registry, attach per-algorithm metrics, and run full A-vs-B comparison.

        Steps
        -----
        1. GroundTruthRegistry.solve() — live, same graph state as algorithms
        2. Run primary and secondary algorithms
        3. MetricsComputer.attach_metrics() for each
        4. AlgoComparator.compare_pair() — all 5 outputs
        """
        qid = params.get("query_id", 0)

        # Step 1: Ground truth — live computation, never precomputed
        gt_result: GroundTruthResult = self.gt.solve(family, params)
        gt_ids = gt_result.ids

        if gt_result.clipped:
            logger.debug(
                "GT clip [%s q%d]: k_used=%d reason=%s",
                family, qid, gt_result.k_used, gt_result.clip_reason,
            )

        # Step 2: Run both algorithms
        if family == "hnsw":
            p = self.hnsw.search_neighbor(params, "hnsw")
            s = self.hnsw.search_neighbor(params, "nsg")
        elif family == "scann":
            p = self.scann.search_path(params, "scann")
            s = self.scann.search_path(params, "ivf_flat")
        elif family == "lsh":
            p = self.lsh.search_content(params, "lsh")
            s = self.lsh.search_content(params, "simhash")
        elif family == "annoy":
            p = self.annoy.search_rank(params, "annoy")
            s = self.annoy.search_rank(params, "vp_tree")
        else:
            raise ValueError(f"Unknown family: {family!r}")

        # Step 3: Per-algorithm metrics
        payload_bytes = self._payload_bytes(p.result_ids, p.result_edges)
        brute_force_nodes = max(len(gt_ids), 1)
        eval_extra = params.get("eval_extra", {})

        p.metrics.update(
            self.metrics.attach_metrics(
                family, qid, p, gt_ids,
                brute_force_nodes, payload_bytes, extra=eval_extra,
            )
        )
        s.metrics.update(
            self.metrics.attach_metrics(
                family, qid, s, gt_ids,
                brute_force_nodes, payload_bytes, extra=eval_extra,
            )
        )

        # Step 4: A-vs-B comparison (all 5 required outputs)
        graded_relevance = gt_result.extra.get("graded_relevance")
        comparison = None
        try:
            comparison = self.comparator.compare_pair(
                result_a=p,
                result_b=s,
                ground_truth_ids=gt_ids,
                family=family,
                query_id=qid,
                graded_relevance=graded_relevance,
            )
        except Exception as exc:
            logger.warning(
                "AlgoComparator.compare_pair failed [%s q%d]: %s", family, qid, exc
            )

        return FamilyRun(
            family=family,
            primary_result=p,
            secondary_result=s,
            ground_truth=gt_result,
            ground_truth_ids=gt_ids,
            comparison=comparison,
            payload_bytes=payload_bytes,
            extra=eval_extra,
        )

    def clip_rate(self) -> dict:
        """Aggregate K-clip statistics from the GT registry."""
        return self.gt.clip_rate()

    def stability_report(self, family: str, query_id: int) -> dict:
        """Per-algo stability data after STABILITY_RUNS executions."""
        return self.comparator.stability_report(family, query_id)

    def reset_evaluation_state(self) -> None:
        """
        Clear accumulated stability and clip history between evaluation runs.
        Call this before starting a fresh evaluation to avoid contamination.
        """
        self.gt.reset_clip_log()
        self.comparator.reset_stability()
        logger.info("Evaluation state reset.")

    def invalidate_index_cache(self) -> None:
        """
        Delete all cache files in index_cache/ and force a rebuild on the next
        restart.

        Use this when you need to force a rebuild without changing GRAPH_DIR
        content or bumping CACHE_VERSION — for example, after changing algorithm
        hyperparameters that are not reflected in the index data structures.

        Does NOT trigger a rebuild in the current process — the live indexes
        remain in memory unchanged.  Restart the server after calling this.
        """
        if not os.path.isdir(_CACHE_DIR):
            logger.info("No cache directory found — nothing to invalidate.")
            return
        deleted = 0
        for filename in os.listdir(_CACHE_DIR):
            if filename.endswith(".pkl"):
                try:
                    os.remove(os.path.join(_CACHE_DIR, filename))
                    deleted += 1
                except OSError as exc:
                    logger.warning("Could not delete cache file %s: %s", filename, exc)
        logger.info(
            "Index cache invalidated: %d file(s) deleted from %s.", deleted, _CACHE_DIR
        )


_runner: SearchAlgorithmRunner | None = None
_runner_lock = __import__("threading").Lock()


def get_algo_runner() -> SearchAlgorithmRunner:
    global _runner
    if _runner is not None:
        return _runner
    with _runner_lock:
        if _runner is None:
            _runner = SearchAlgorithmRunner(get_engine())
    return _runner
