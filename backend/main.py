"""
main.py
=======
FastAPI backend for the Enron graph engine evaluation system.

Run
---
    uvicorn main:app --reload --port 8000

Then test in Postman at http://localhost:8000

Endpoints
---------
POST /query          — run any of the 40 structured queries, get nodes +
                       edges + full eval metrics
GET  /health         — liveness check
GET  /schema         — all 40 query templates with examples
GET  /engine/stats   — graph size, index counts, algorithm build times
GET  /eval/clip-rate — K-clip statistics from GroundTruthRegistry
GET  /eval/stability/{family}/{query_id}
                     — per-algo stability stddev after repeated runs

Response contract (all endpoints)
----------------------------------
Every response is JSON.  /query always returns:
  {
    "nodes":  [ ... ],
    "edges":  [ ... ],
    "meta":   { ... },   ← see RESPONSE SHAPE comment below
    "error":  null | "message"
  }

Changes from previous version
------------------------------
1. QueryRequest now accepts an optional `query_id` field (int | None).

   Previously, the dispatcher inferred the Q-number (1–40) from the raw query
   string via a keyword pattern-matching function (_infer_query_id).  This
   inference is fragile: if two query patterns share keywords, the wrong slot
   gets the evaluation metrics.

   Clients can now pass the correct Q-number explicitly:

       POST /query
       {
         "query":    "TOP_COMMUNICATORS LIMIT 10",
         "query_id": 25
       }

   When query_id is supplied, it is threaded through to the dispatcher and
   used directly — _infer_query_id is skipped entirely.  When query_id is
   omitted or null, inference runs as before, so all existing Postman
   collections and integrations continue to work unchanged.

   query_id is validated to be in [1, 40] when provided.  Out-of-range values
   are rejected with a 422 Unprocessable Entity before the query runs.

2. Stability warm-up background task (on_startup).

   StabilityRecord in algo_comparison.py accumulates recall/NDCG stddev data
   only after STABILITY_RUNS (10) identical queries have been executed.
   Previously there was no automated mechanism to run each query N times — a
   human had to call each query manually in Postman, which was impractical.

   A startup background thread now drives the warm-up automatically:

   Queries covered : Q1–Q30 (the 30 algorithm-family queries that produce
                     algo_traces and have metrics).  Q31–Q40 are index-only
                     and have no stability data.

   Representative queries: one canonical example per Q-number is drawn from
                     QUERY_SCHEMA (the same list returned by GET /schema).
                     These examples use well-known Enron principals as seeds,
                     so they will work on any build of the corpus.

   Run count       : STABILITY_RUNS (imported from normalization_config).
                     Each query is run exactly this many times so that
                     StabilityRecord reaches the is_ready = True threshold.

   Threading       : the warm-up runs in a daemon thread so it never blocks
                     startup.  The first real query from a client will be
                     served immediately — warm-up runs in parallel.

   Ordering        : all STABILITY_RUNS repetitions for Q1 complete before
                     Q2 starts, and so on.  This matches the sequential
                     pattern of a human tester and avoids interleaving
                     stability windows across queries.

   Error handling  : any exception in a warm-up iteration is logged and
                     skipped — a warm-up failure is non-fatal and does not
                     affect live query serving.

   GET /eval/stability/{family}/{query_id} will return is_ready = True for
   algorithm-family queries once the background thread has finished that
   query's STABILITY_RUNS repetitions.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from query_layer import run_query
from graph_engine import get_engine
import nl_query as _nl_query
from search_algorithms import get_algo_runner
from normalization_config import STABILITY_RUNS

logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Enron Graph Engine — Evaluation API",
    description=(
        "40-query / 8-algorithm graph evaluation backend. "
        "POST a structured query string to /query. "
        "Full eval metrics (recall, NDCG, latency, Jaccard overlap, "
        "algo comparison, ground-truth trace) are returned in meta."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Body for POST /query.

    Fields
    ------
    query : str
        A structured query string. See GET /schema for all 40 templates.
        Examples:
          'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH'
          'PATH FROM "ken.lay@enron.com" TO "jeff.skilling@enron.com"'
          'FIND Email WHERE keyword = "bankruptcy" LIMIT 20'
          'TOP_COMMUNICATORS LIMIT 10'

    query_id : int | None  (optional)
        The explicit Q-number (1–40) for this query.  When provided, the
        dispatcher uses it directly for metric attribution instead of
        inferring it from the query string via pattern matching.

        Providing query_id eliminates the risk of metrics being attributed
        to the wrong evaluation slot when two query patterns share keywords.

        Omit (or pass null) to use the existing inference logic — all
        existing Postman collections continue to work unchanged.
    """
    query: str
    query_id: int | None = Field(
        default=None,
        description="Explicit Q-number (1–40). Skips pattern-matching inference when supplied.",
    )

    @field_validator("query_id")
    @classmethod
    def validate_query_id(cls, v: int | None) -> int | None:
        if v is not None and not (1 <= v <= 40):
            raise ValueError("query_id must be between 1 and 40 inclusive")
        return v


class QueryResponse(BaseModel):
    """
    Response from POST /query.

    Fields
    ------
    nodes : list[dict]
        Node dicts ready for graph rendering.  Shape varies by node type:
          Person  → {id, type, name, email, domain, degree, sent_count, ...}
          Email   → {id, type, subject, timestamp, sender, topic_id, ...}
          Topic   → {id, type, label, email_count, ...}

    edges : list[dict]
        Edge dicts.  Shape:
          {id, type, source, target, weight?, timestamp?, ...}

    meta : dict
        Always contains:
          query_type    str    — parsed query constant (e.g. "EXPAND")
          algo_family   str    — "hnsw"|"scann"|"lsh"|"annoy"|"index"
          time_ms       float  — total wall-clock ms
          node_count    int
          edge_count    int

        For algorithm-family queries (Q1–Q30), also contains:
          primary_algo          str
          secondary_algo        str
          ground_truth_count    int
          ground_truth_clipped  bool
          ground_truth_k_used   int
          algo_traces           list[dict]  — per-algo timing + counts + metrics
          query_trace           dict        — backend_compute_ms, serialization_ms,
                                             payload_bytes, result_count,
                                             render_ms (null until frontend ping),
                                             end_to_end_ms (null until frontend ping)
          algo_comparison       dict        — delta_latency_ms, delta_recall,
                                             jaccard_overlap, metric_winners,
                                             stability, tradeoff flag

    error : str | None
        None on success, error message string on failure.
        HTTP status is always 200 — check this field to detect errors.
    """
    nodes: list[dict]
    edges: list[dict]
    meta: dict
    error: str | None


# ── Stability warm-up ─────────────────────────────────────────────────────────

# One representative example per algorithm-family Q-number (Q1–Q30).
# These are taken verbatim from QUERY_SCHEMA["example"] below, so they
# are always in sync with what GET /schema documents.
#
# Q31–Q40 are index-only and produce no stability data — excluded.

_WARMUP_QUERIES: list[tuple[int, str]] = [
    # HNSW family (Q1–Q10)
    (1,  'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH'),
    (2,  'EXPAND "ken.lay@enron.com" DEPTH 2 EDGE_TYPE COMMUNICATES_WITH LIMIT 40'),
    (3,  'EXPAND "jeff.skilling@enron.com" DEPTH 2 EDGE_TYPE FORWARDED_TO'),
    (4,  'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE WORKS_WITH'),
    (5,  'EXPAND "email_abc123" EDGE_TYPE REPLIED_TO DEPTH 3'),
    (6,  'FREQUENT_COLLABORATORS "ken.lay@enron.com" MIN_WEIGHT 5'),
    (7,  'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH TARGET "jeff.skilling@enron.com"'),
    (8,  'EXTERNAL_CONTACTS "ken.lay@enron.com"'),
    (9,  'MUTUAL_CONTACTS "ken.lay@enron.com" "jeff.skilling@enron.com"'),
    (10, 'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH BEFORE "2001-08-14"'),
    # ScaNN family (Q11–Q18)
    (11, 'PATH FROM "ken.lay@enron.com" TO "jeff.skilling@enron.com"'),
    (12, 'PATH FROM "sherron.watkins@enron.com" TO "ken.lay@enron.com"'),
    (13, 'PATH FROM "ken.lay@enron.com" TO "external@sec.gov"'),
    (14, 'ALL_PATHS "ken.lay@enron.com" "andrew.fastow@enron.com" MAX_DEPTH 4'),
    (15, 'FIND Email BETWEEN "ken.lay@enron.com" AND "jeff.skilling@enron.com" TOPIC "California Energy Crisis"'),
    (16, 'FIND Email BETWEEN "ken.lay@enron.com" AND "jeff.skilling@enron.com"'),
    (17, 'FIND Person WHERE interest = "California Energy Crisis" AND domain = "enron.com"'),
    (18, 'FIND Person WHERE interest = "California Energy Crisis" AND interest = "Bankruptcy"'),
    # LSH family (Q19–Q24)
    (19, 'FIND Email WHERE keyword = "bankruptcy" LIMIT 50'),
    (20, 'FIND Email WHERE keyword IN ["shredding", "documents", "auditors"] LIMIT 20'),
    (21, 'FIND Email WHERE topic = "California Energy Crisis" AFTER "2001-06-01" LIMIT 50'),
    (22, 'WHO_DISCUSSES "California Energy Crisis"'),
    (23, 'FIND Email WHERE topic = "Bankruptcy" RECIPIENT_TYPE external LIMIT 30'),
    (24, 'FIND Thread WHERE topic_drift = true LIMIT 20'),
    # Annoy family (Q25–Q30)
    (25, 'TOP_COMMUNICATORS LIMIT 10'),
    (26, 'MOST_CONNECTED LIMIT 10'),
    (27, 'SIMILAR_TO "ken.lay@enron.com" LIMIT 10'),
    (28, 'TOP_SPECIALISTS "California Energy Crisis" LIMIT 10'),
    (29, 'TOP_GENERALISTS LIMIT 10'),
    (30, 'SIMILAR_TO "ken.lay@enron.com" LIMIT 10 NO_DIRECT_EDGE'),
]


def _run_stability_warmup() -> None:
    """
    Background thread target: run each algorithm-family query STABILITY_RUNS
    times so StabilityRecord reaches is_ready = True for all 30 slots.

    All STABILITY_RUNS repetitions for each query complete before moving to
    the next query, matching the sequential pattern that AlgoComparator
    expects for its sliding window.

    Errors in individual iterations are logged and skipped — a warm-up
    failure is non-fatal.
    """
    logger.info(
        "[stability_warmup] Starting: %d queries × %d runs each.",
        len(_WARMUP_QUERIES),
        STABILITY_RUNS,
    )
    t_start = time.perf_counter()

    for query_id, query_str in _WARMUP_QUERIES:
        for run_idx in range(STABILITY_RUNS):
            try:
                # Pass query_id explicitly so metrics are attributed to the
                # correct slot — no pattern-matching ambiguity during warm-up.
                run_query(query_str, explicit_query_id=query_id)
            except Exception as exc:
                logger.warning(
                    "[stability_warmup] Q%d run %d/%d failed (skipped): %s",
                    query_id, run_idx + 1, STABILITY_RUNS, exc,
                )
        logger.debug(
            "[stability_warmup] Q%d complete (%d runs).", query_id, STABILITY_RUNS
        )

    elapsed_s = (time.perf_counter() - t_start)
    logger.info(
        "[stability_warmup] Done: %d queries × %d runs in %.1fs.",
        len(_WARMUP_QUERIES),
        STABILITY_RUNS,
        elapsed_s,
    )


@app.on_event("startup")
def startup_event() -> None:
    """
    Launch the stability warm-up in a background daemon thread.

    Disabled by default — the 300 algorithm runs starve the server of CPU
    via Python's GIL, making it unresponsive for minutes after startup.
    Set ENABLE_WARMUP=1 environment variable to re-enable.
    """
    import os
    if os.environ.get("ENABLE_WARMUP", "0") == "1":
        warmup_thread = threading.Thread(
            target=_run_stability_warmup,
            name="stability-warmup",
            daemon=True,
        )
        warmup_thread.start()
        logger.info("[startup] Stability warm-up thread started.")
    else:
        logger.info("[startup] Stability warm-up SKIPPED (set ENABLE_WARMUP=1 to enable).")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness check. Returns 200 immediately — engine not exercised."""
    return {"status": "ok", "timestamp": time.time()}


@app.post("/query", response_model=QueryResponse)
def query_endpoint(body: QueryRequest):
    """
    Run any of the 40 structured queries.

    Returns nodes, edges, and full evaluation metrics in meta.
    Never raises — errors are returned as {error: "..."} with HTTP 200.

    See GET /schema for all query templates.

    Pass `query_id` (1–40) in the request body to skip pattern-matching
    inference and attribute metrics to the correct evaluation slot directly.
    """
    result = run_query(body.query, explicit_query_id=body.query_id)
    return result


# ── Natural-language query ────────────────────────────────────────────────────

class NlQueryRequest(BaseModel):
    """Body for POST /nl_query."""
    text: str = Field(..., description="Plain-English question about the Enron email graph.")
    run: bool = Field(
        default=True,
        description="If true (default), translate AND execute. If false, translate only.",
    )


class NlQueryResponse(BaseModel):
    """Response from POST /nl_query."""
    structured_query: str
    query_id: int
    explanation: str
    used_llm: bool
    nodes: list[dict] = []
    edges: list[dict] = []
    meta: dict = {}
    error: str | None = None


@app.post("/nl_query", response_model=NlQueryResponse)
def nl_query_endpoint(body: NlQueryRequest):
    """
    Accept plain English, translate to DSL via LLM (Groq llama-3.1-8b-instant,
    free tier), then execute.  Set GROQ_API_KEY env var to enable LLM.
    Falls back to regex heuristic when key is absent.
    """
    translation = _nl_query.translate(body.text)
    structured   = translation["query"]
    query_id     = translation["query_id"]
    explanation  = translation.get("explanation", "")
    used_llm     = translation.get("used_llm", False)
    tl_error     = translation.get("error")

    if not body.run:
        return NlQueryResponse(
            structured_query=structured,
            query_id=query_id,
            explanation=explanation,
            used_llm=used_llm,
            error=tl_error,
        )

    result = run_query(structured, explicit_query_id=query_id)
    exec_error = result.get("error")
    combined_error = " | ".join(filter(None, [tl_error, exec_error])) or None

    return NlQueryResponse(
        structured_query=structured,
        query_id=query_id,
        explanation=explanation,
        used_llm=used_llm,
        nodes=result.get("nodes", []),
        edges=result.get("edges", []),
        meta=result.get("meta", {}),
        error=combined_error,
    )


@app.get("/engine/stats")
def engine_stats():
    """
    Graph size statistics and algorithm index build times.

    Returns
    -------
    {
      "graph": {
        "person_count":   int,
        "email_count":    int,
        "topic_count":    int,
        "edge_count":     int,
        "keyword_count":  int,
        "thread_count":   int
      },
      "algo_indexes": {
        "hnsw":  { "build_time_ms": float, "index_size_bytes": int },
        "scann": { "build_time_ms": float, "index_size_bytes": int },
        "lsh":   { "build_time_ms": float, "index_size_bytes": int },
        "annoy": { "build_time_ms": float, "index_size_bytes": int }
      }
    }
    """
    g = get_engine()
    runner = get_algo_runner()

    return {
        "graph": {
            "person_count":  len(g.get_all_real_person_ids()),
            "email_count":   len(g.get_nodes_by_type("Email")),
            "topic_count":   len(g.topic_index),
            "edge_count":    g.edge_count() if hasattr(g, "edge_count") else None,
            "keyword_count": len(g.keyword_index) if hasattr(g, "keyword_index") else None,
            "thread_count":  len(g.thread_index) if hasattr(g, "thread_index") else None,
        },
        "algo_indexes": {
            "hnsw": {
                "build_time_ms":  round(runner.hnsw.build_time_ms, 3),
                "index_size_bytes": runner.hnsw.index_size_bytes,
            },
            "scann": {
                "build_time_ms":  round(runner.scann.build_time_ms, 3),
                "index_size_bytes": runner.scann.index_size_bytes,
            },
            "lsh": {
                "build_time_ms":  round(runner.lsh.build_time_ms, 3),
                "index_size_bytes": runner.lsh.index_size_bytes,
            },
            "annoy": {
                "build_time_ms":  round(runner.annoy.build_time_ms, 3),
                "index_size_bytes": runner.annoy.index_size_bytes,
            },
        },
    }


@app.get("/eval/clip-rate")
def eval_clip_rate():
    """
    Ground-truth K-clip statistics from GroundTruthRegistry.

    A clip occurs when the ground truth set for a specific query has
    fewer members than FAMILY_K[family].  If the clip rate exceeds 30%
    for any family, the K choice for that family is wrong for the dataset.

    Returns
    -------
    {
      "clip_rate_by_family": {
        "hnsw":  { "clip_count": int, "total": int, "rate": float },
        ...
      },
      "warn_threshold": 0.30
    }
    """
    runner = get_algo_runner()
    return {
        "clip_rate_by_family": runner.clip_rate(),
        "warn_threshold": 0.30,
    }


@app.get("/eval/stability/{family}/{query_id}")
def eval_stability(family: str, query_id: int):
    """
    Per-algorithm stability report for a given family and query ID.

    Stability = stddev of recall and NDCG across the last 10 repeated
    identical runs.  Meaningful only after STABILITY_RUNS (10) executions.

    The startup warm-up thread automatically drives STABILITY_RUNS
    repetitions for all 30 algorithm-family queries (Q1–Q30) in the
    background, so is_ready will be True for each slot once the thread
    reaches it — typically within a few minutes of server startup.

    Path params
    -----------
    family   : "hnsw" | "scann" | "lsh" | "annoy"
    query_id : 1–40

    Returns
    -------
    {
      "family": str,
      "query_id": int,
      "primary":   { "algo": str, "stddev_recall": float, "stddev_ndcg": float, "ready": bool },
      "secondary": { "algo": str, "stddev_recall": float, "stddev_ndcg": float, "ready": bool }
    }
    """
    runner = get_algo_runner()
    report = runner.stability_report(family, query_id)
    return {"family": family, "query_id": query_id, **report}


@app.get("/schema")
def schema():
    """
    All 40 query templates with copy-paste examples for Postman.

    Each entry:  { query_id, family, template, example, description }
    """
    return {
        "usage": (
            'POST /query with body {"query": "<paste example here>"}'
            ' — optionally add "query_id": <N> to skip pattern-matching inference.'
        ),
        "note": (
            "Strings containing @ or spaces must be double-quoted inside the query. "
            "Dates must be ISO-8601 (YYYY-MM-DD)."
        ),
        "queries": QUERY_SCHEMA,
    }


# ── Query schema reference (returned by GET /schema) ─────────────────────────

QUERY_SCHEMA: list[dict[str, Any]] = [
    # ── HNSW family (Q1–Q10) — neighbor traversal ────────────────────────────
    {
        "query_id": 1,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXPAND "<email>" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH',
        "example": 'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH',
        "description": "All depth-1 communication neighbours of a person. Results sorted by edge weight (message count) descending.",
        "eval_metrics": ["recall@10", "ndcg@10", "kendall_tau", "nodes_visited", "latency_ms"],
    },
    {
        "query_id": 2,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXPAND "<email>" DEPTH 2 EDGE_TYPE COMMUNICATES_WITH LIMIT <n>',
        "example": 'EXPAND "ken.lay@enron.com" DEPTH 2 EDGE_TYPE COMMUNICATES_WITH LIMIT 40',
        "description": "Depth-2 communication ego-network, capped at LIMIT nodes.",
        "eval_metrics": ["recall@10", "ndcg@10", "nodes_visited", "latency_ms"],
    },
    {
        "query_id": 3,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXPAND "<email>" DEPTH 2 EDGE_TYPE FORWARDED_TO',
        "example": 'EXPAND "jeff.skilling@enron.com" DEPTH 2 EDGE_TYPE FORWARDED_TO',
        "description": "Forwarded-email propagation network up to depth 2.",
        "eval_metrics": ["recall@10", "nodes_visited", "latency_ms"],
    },
    {
        "query_id": 4,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXPAND "<email>" DEPTH 1 EDGE_TYPE WORKS_WITH',
        "example": 'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE WORKS_WITH',
        "description": "Organisational co-workers (WORKS_WITH edges) at depth 1.",
        "eval_metrics": ["recall@10", "nodes_visited", "latency_ms"],
    },
    {
        "query_id": 5,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXPAND "<email_id>" EDGE_TYPE REPLIED_TO DEPTH 3',
        "example": 'EXPAND "email_abc123" EDGE_TYPE REPLIED_TO DEPTH 3',
        "description": "Reply-chain graph rooted at a specific email, depth 3.",
        "eval_metrics": ["recall@10", "nodes_visited", "latency_ms"],
    },
    {
        "query_id": 6,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'FREQUENT_COLLABORATORS "<email>" MIN_WEIGHT <n>',
        "example": 'FREQUENT_COLLABORATORS "ken.lay@enron.com" MIN_WEIGHT 5',
        "description": "People who exchanged >= MIN_WEIGHT messages with the target. Ground truth = full BFS sorted by weight descending; Kendall τ measures rank ordering quality.",
        "eval_metrics": ["recall@10", "kendall_tau", "precision@10", "latency_ms"],
    },
    {
        "query_id": 7,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXPAND "<email>" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH TARGET "<email2>"',
        "example": 'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH TARGET "jeff.skilling@enron.com"',
        "description": "Check whether two people are direct communication neighbours.",
        "eval_metrics": ["recall@10", "latency_ms"],
    },
    {
        "query_id": 8,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXTERNAL_CONTACTS "<email>"',
        "example": 'EXTERNAL_CONTACTS "ken.lay@enron.com"',
        "description": "All non-enron.com contacts of a person.",
        "eval_metrics": ["recall@10", "latency_ms"],
    },
    {
        "query_id": 9,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'MUTUAL_CONTACTS "<email1>" "<email2>"',
        "example": 'MUTUAL_CONTACTS "ken.lay@enron.com" "jeff.skilling@enron.com"',
        "description": "People both parties communicate with (set intersection).",
        "eval_metrics": ["recall@10", "jaccard_overlap", "latency_ms"],
    },
    {
        "query_id": 10,
        "family": "hnsw",
        "algo_pair": "HNSW vs NSG",
        "template": 'EXPAND "<email>" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH BEFORE "<YYYY-MM-DD>"',
        "example": 'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH BEFORE "2001-08-14"',
        "description": "Contacts before a specific date (e.g. pre-Skilling resignation). AFTER also supported.",
        "eval_metrics": ["recall@10", "latency_ms"],
    },

    # ── ScaNN family (Q11–Q18) — path + cluster ───────────────────────────────
    {
        "query_id": 11,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'PATH FROM "<email>" TO "<email2>"',
        "example": 'PATH FROM "ken.lay@enron.com" TO "jeff.skilling@enron.com"',
        "description": "Shortest communication path between two people. Ground truth = Dijkstra on live graph.",
        "eval_metrics": ["path_stretch", "path_length", "nodes_visited", "latency_ms"],
    },
    {
        "query_id": 12,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'PATH FROM "<email>" TO "<email2>"',
        "example": 'PATH FROM "sherron.watkins@enron.com" TO "ken.lay@enron.com"',
        "description": "Shortest path exercising the bridge-routing fallback (different topic clusters).",
        "eval_metrics": ["path_stretch", "nodes_visited", "latency_ms"],
    },
    {
        "query_id": 13,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'PATH FROM "<email>" TO "<external_email>"',
        "example": 'PATH FROM "ken.lay@enron.com" TO "external@sec.gov"',
        "description": "Cross-domain path to an external contact.",
        "eval_metrics": ["path_stretch", "latency_ms"],
    },
    {
        "query_id": 14,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'ALL_PATHS "<email>" "<email2>" MAX_DEPTH <n>',
        "example": 'ALL_PATHS "ken.lay@enron.com" "andrew.fastow@enron.com" MAX_DEPTH 4',
        "description": "All simple paths up to MAX_DEPTH (capped at 4 by normalization_config.ALL_PATHS_MAX_DEPTH). Ground truth = full DFS enumeration at same cap.",
        "eval_metrics": ["path_completeness", "path_stretch", "latency_ms"],
    },
    {
        "query_id": 15,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'FIND Email BETWEEN "<email>" AND "<email2>" TOPIC "<topic>"',
        "example": 'FIND Email BETWEEN "ken.lay@enron.com" AND "jeff.skilling@enron.com" TOPIC "California Energy Crisis"',
        "description": "Emails exchanged between two people on a specific topic.",
        "eval_metrics": ["recall@5", "latency_ms"],
    },
    {
        "query_id": 16,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'FIND Email BETWEEN "<email>" AND "<email2>"',
        "example": 'FIND Email BETWEEN "ken.lay@enron.com" AND "jeff.skilling@enron.com"',
        "description": "All emails exchanged between two people, all topics.",
        "eval_metrics": ["recall@5", "latency_ms"],
    },
    {
        "query_id": 17,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'FIND Person WHERE interest = "<topic>" AND domain = "<domain>"',
        "example": 'FIND Person WHERE interest = "California Energy Crisis" AND domain = "enron.com"',
        "description": "People with a topic interest in a specific email domain.",
        "eval_metrics": ["recall@5", "latency_ms"],
    },
    {
        "query_id": 18,
        "family": "scann",
        "algo_pair": "ScaNN vs IVF-Flat",
        "template": 'FIND Person WHERE interest = "<topic1>" AND interest = "<topic2>"',
        "example": 'FIND Person WHERE interest = "California Energy Crisis" AND interest = "Bankruptcy"',
        "description": "Bridge nodes who discuss both topics (cross-cluster connectors).",
        "eval_metrics": ["recall@5", "latency_ms"],
    },

    # ── LSH family (Q19–Q24) — content / fingerprint ──────────────────────────
    {
        "query_id": 19,
        "family": "lsh",
        "algo_pair": "LSH vs SimHash",
        "template": 'FIND Email WHERE keyword = "<keyword>" LIMIT <n>',
        "example": 'FIND Email WHERE keyword = "bankruptcy" LIMIT 50',
        "description": "Emails containing a keyword. Ground truth = exact posting list scan. LSH/SimHash retrieve candidates via band-hash / hamming-neighbour expansion.",
        "eval_metrics": ["recall@20", "precision@20", "false_positive_rate", "latency_ms"],
        "note": "NDCG skipped — LSH and SimHash return unranked sets (is_ranked=False).",
    },
    {
        "query_id": 20,
        "family": "lsh",
        "algo_pair": "LSH vs SimHash",
        "template": 'FIND Email WHERE keyword IN ["<kw1>", "<kw2>", "<kw3>"] LIMIT <n>',
        "example": 'FIND Email WHERE keyword IN ["shredding", "documents", "auditors"] LIMIT 20',
        "description": "Emails matching any of several keywords (union of posting lists).",
        "eval_metrics": ["recall@20", "precision@20", "false_positive_rate", "latency_ms"],
    },
    {
        "query_id": 21,
        "family": "lsh",
        "algo_pair": "LSH vs SimHash",
        "template": 'FIND Email WHERE topic = "<topic>" AFTER "<YYYY-MM-DD>" LIMIT <n>',
        "example": 'FIND Email WHERE topic = "California Energy Crisis" AFTER "2001-06-01" LIMIT 50',
        "description": "Topic-filtered emails after a cutoff date.",
        "eval_metrics": ["recall@20", "precision@20", "latency_ms"],
    },
    {
        "query_id": 22,
        "family": "lsh",
        "algo_pair": "LSH vs SimHash",
        "template": 'WHO_DISCUSSES "<topic>"',
        "example": 'WHO_DISCUSSES "California Energy Crisis"',
        "description": "People (not emails) who sent messages on a topic.",
        "eval_metrics": ["recall@20", "precision@20", "latency_ms"],
    },
    {
        "query_id": 23,
        "family": "lsh",
        "algo_pair": "LSH vs SimHash",
        "template": 'FIND Email WHERE topic = "<topic>" RECIPIENT_TYPE external LIMIT <n>',
        "example": 'FIND Email WHERE topic = "Bankruptcy" RECIPIENT_TYPE external LIMIT 30',
        "description": "Topic emails sent to external (non-enron.com) recipients.",
        "eval_metrics": ["recall@20", "precision@20", "latency_ms"],
    },
    {
        "query_id": 24,
        "family": "lsh",
        "algo_pair": "LSH vs SimHash",
        "template": 'FIND Thread WHERE topic_drift = true LIMIT <n>',
        "example": 'FIND Thread WHERE topic_drift = true LIMIT 20',
        "description": "Email threads that changed topic (canonical_topic_id differs across messages). Fingerprint similarity buckets detect drift.",
        "eval_metrics": ["recall@20", "spearman_rho", "latency_ms"],
    },

    # ── Annoy family (Q25–Q30) — vector similarity ────────────────────────────
    {
        "query_id": 25,
        "family": "annoy",
        "algo_pair": "Annoy vs VP-Tree",
        "template": 'TOP_COMMUNICATORS LIMIT <n>',
        "example": 'TOP_COMMUNICATORS LIMIT 10',
        "description": "Top senders by sent-count, then vector-proximity ranked. Ground truth = brute-force L1 against all 24-dim feature vectors, run live.",
        "eval_metrics": ["recall@10", "ndcg@10_graded", "dimensional_sensitivity_gap", "latency_ms"],
    },
    {
        "query_id": 26,
        "family": "annoy",
        "algo_pair": "Annoy vs VP-Tree",
        "template": 'MOST_CONNECTED LIMIT <n>',
        "example": 'MOST_CONNECTED LIMIT 10',
        "description": "Most-connected persons by degree, then vector-proximity ranked.",
        "eval_metrics": ["recall@10", "ndcg@10_graded", "latency_ms"],
    },
    {
        "query_id": 27,
        "family": "annoy",
        "algo_pair": "Annoy vs VP-Tree",
        "template": 'SIMILAR_TO "<email>" LIMIT <n>',
        "example": 'SIMILAR_TO "ken.lay@enron.com" LIMIT 10',
        "description": "Persons with the most similar 24-dim feature vector (L1 distance).",
        "eval_metrics": ["recall@10", "ndcg@10_graded", "jaccard_overlap", "latency_ms"],
    },
    {
        "query_id": 28,
        "family": "annoy",
        "algo_pair": "Annoy vs VP-Tree",
        "template": 'TOP_SPECIALISTS "<topic>" LIMIT <n>',
        "example": 'TOP_SPECIALISTS "California Energy Crisis" LIMIT 10',
        "description": "People with feature vectors most specialised for a topic.",
        "eval_metrics": ["recall@10", "ndcg@10_graded", "latency_ms"],
    },
    {
        "query_id": 29,
        "family": "annoy",
        "algo_pair": "Annoy vs VP-Tree",
        "template": 'TOP_GENERALISTS LIMIT <n>',
        "example": 'TOP_GENERALISTS LIMIT 10',
        "description": "People whose feature vectors are closest to the global centroid (broadest engagement).",
        "eval_metrics": ["recall@10", "ndcg@10_graded", "latency_ms"],
    },
    {
        "query_id": 30,
        "family": "annoy",
        "algo_pair": "Annoy vs VP-Tree",
        "template": 'SIMILAR_TO "<email>" LIMIT <n> NO_DIRECT_EDGE',
        "example": 'SIMILAR_TO "ken.lay@enron.com" LIMIT 10 NO_DIRECT_EDGE',
        "description": "Vector-similar people who have never directly communicated with the target.",
        "eval_metrics": ["recall@10", "ndcg@10_graded", "latency_ms"],
    },

    # ── Index-only (Q31–Q40) — no algorithm competition ──────────────────────
    {
        "query_id": 31,
        "family": "index",
        "algo_pair": None,
        "template": 'FIND Person WHERE email = "<email>"',
        "example": 'FIND Person WHERE email = "ken.lay@enron.com"',
        "description": "Exact person lookup by email address. Hash index, O(1).",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 32,
        "family": "index",
        "algo_pair": None,
        "template": 'FIND Email WHERE id = "<email_id>"',
        "example": 'FIND Email WHERE id = "email_abc123"',
        "description": "Exact email lookup by node ID.",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 33,
        "family": "index",
        "algo_pair": None,
        "template": 'FIND Topic WHERE label = "<label>"',
        "example": 'FIND Topic WHERE label = "California Energy Crisis"',
        "description": "Topic node lookup by canonical label (case-insensitive).",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 34,
        "family": "index",
        "algo_pair": None,
        "template": 'TOP_TOPICS LIMIT <n>',
        "example": 'TOP_TOPICS LIMIT 10',
        "description": "Top topics by email_count, sorted descending.",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 35,
        "family": "index",
        "algo_pair": None,
        "template": 'TOP_KEYWORDS LIMIT <n>',
        "example": 'TOP_KEYWORDS LIMIT 20',
        "description": "Top keywords by document frequency.",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 36,
        "family": "index",
        "algo_pair": None,
        "template": 'THREAD "<thread_id>"',
        "example": 'THREAD "thread_abc123"',
        "description": "All emails in a thread, chronological order. Thread reconstruction accuracy measured via tree edit distance.",
        "eval_metrics": ["thread_reconstruction_accuracy"],
    },
    {
        "query_id": 37,
        "family": "index",
        "algo_pair": None,
        "template": 'LONGEST_THREADS LIMIT <n>',
        "example": 'LONGEST_THREADS LIMIT 10',
        "description": "Threads with the most messages, sorted descending.",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 38,
        "family": "index",
        "algo_pair": None,
        "template": 'THREAD_PARTICIPANTS "<thread_id>"',
        "example": 'THREAD_PARTICIPANTS "thread_abc123"',
        "description": "Unique people who sent or received messages in a thread.",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 39,
        "family": "index",
        "algo_pair": None,
        "template": 'FIND Thread WHERE size > <n>',
        "example": 'FIND Thread WHERE size > 10',
        "description": "Threads with more than N messages. Supports >, <, >=, <=. Boundary extracted without bisect to avoid off-by-one errors.",
        "eval_metrics": ["payload_correctness"],
    },
    {
        "query_id": 40,
        "family": "index",
        "algo_pair": None,
        "template": 'CONVERSATION_TREE "<email_id>"',
        "example": 'CONVERSATION_TREE "email_abc123"',
        "description": "Full reply tree rooted at a specific email. Structural accuracy measured via normalised tree edit distance.",
        "eval_metrics": ["thread_reconstruction_accuracy"],
    },
]
