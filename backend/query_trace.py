"""
query_trace.py
==============
Typed trace schema for every query response.

Design doc requirement
----------------------
  "Add a query_trace object to every query response that contains:
   backend_compute_ms, serialization_ms, payload_bytes, result_count.
   When the frontend exists, it adds render_ms and time_to_first_result_ms
   to the same trace object and sends it back as a separate telemetry ping.
   This way your backend instrumentation is already complete when the frontend
   arrives, and end-to-end latency is just:
     backend_compute_ms + serialization_ms + network_ms + render_ms
   — all terms already defined."

Current state (what this replaces)
-----------------------------------
Before this module, timing was scattered:
  - result.time_ms          → AlgoResult in algo_base.py
  - serialization_ms = 0.0  → hardcoded magic number in query_dispatcher.py
  - payload_bytes           → computed ad hoc in search_algorithms._payload_bytes
  - result_count            → len(result.result_ids) repeated in multiple places

This module defines the canonical schema in one place and provides the builder
functions that query_dispatcher.py calls at the serialization boundary.

Frontend contract
-----------------
When the frontend is instrumented, it fills ``FrontendTrace`` and sends it
back as a telemetry ping.  The backend never mocks these fields — the spec
is explicit that mocked frontend latency will be wrong by 20–100ms.

The full end-to-end decomposition once the frontend arrives:
  end_to_end_ms = backend_compute_ms
                + serialization_ms
                + network_ms          ← measured at the frontend
                + render_ms           ← measured at the frontend

Usage
-----
    from query_trace import QueryTrace, build_trace, finalize_serialization

    # 1. Build after algorithm finishes (backend_compute_ms is ready)
    trace = build_trace(
        result=run.primary_result,         # AlgoResult — carries time_ms
        payload_bytes=run.payload_bytes,
        algo_family=family,
        query_id=params.get("query_id", 0),
    )

    # 2. Finalize at the serialization boundary (measures serialization_ms)
    finalize_serialization(trace, serialization_start_ms)

    # 3. Attach to response meta — frontend reads and extends it
    meta["query_trace"] = trace.to_dict()
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


# ── Backend trace (produced at query time) ────────────────────────────────────

@dataclass
class QueryTrace:
    """
    Trace object attached to every query response at the serialization boundary.

    Backend fields (always populated)
    ----------------------------------
    backend_compute_ms  : time from algorithm start to result ready.
                          Source: AlgoResult.time_ms from _Timer in algo_base.py.
    serialization_ms    : time to serialize the result into the response payload.
                          Measured by finalize_serialization() at the boundary.
                          Zero until finalize_serialization() is called.
    payload_bytes       : estimated size of the serialized response.
                          Source: SearchAlgorithmRunner._payload_bytes().
    result_count        : number of nodes in the primary algorithm's result set.

    Frontend fields (populated by the frontend telemetry ping — never mocked)
    ---------------------------------------------------------------------------
    render_ms               : time from response receipt to DOM render complete.
    time_to_first_result_ms : time from query dispatch to first result visible.
    network_ms              : round-trip network time (computed by frontend as
                              receive_timestamp - send_timestamp).

    Diagnostic fields
    -----------------
    algo_family  : which family handled this query ("hnsw"/"scann"/"lsh"/"annoy"/"index")
    query_id     : Q-number (1–40) for cross-run correlation
    trace_id     : monotonic counter for deduplication in telemetry pipelines
    """

    # Backend — set by build_trace()
    backend_compute_ms: float = 0.0
    serialization_ms: float = 0.0
    payload_bytes: int = 0
    result_count: int = 0

    # Frontend — set by the frontend telemetry ping, never by the backend
    render_ms: float | None = None
    time_to_first_result_ms: float | None = None
    network_ms: float | None = None

    # Diagnostics
    algo_family: str = ""
    query_id: int = 0
    trace_id: int = field(default_factory=lambda: _next_trace_id())

    @property
    def end_to_end_ms(self) -> float | None:
        """
        Full end-to-end latency once all terms are known.

        Returns None until the frontend telemetry ping arrives and fills
        render_ms and network_ms.  Never estimated from backend data alone —
        that would produce numbers wrong by 20–100ms.
        """
        if self.render_ms is None or self.network_ms is None:
            return None
        return round(
            self.backend_compute_ms
            + self.serialization_ms
            + self.network_ms
            + self.render_ms,
            3,
        )

    @property
    def backend_total_ms(self) -> float:
        """backend_compute_ms + serialization_ms — the terms the backend owns."""
        return round(self.backend_compute_ms + self.serialization_ms, 3)

    def is_frontend_complete(self) -> bool:
        """True once the frontend ping has filled all frontend fields."""
        return (
            self.render_ms is not None
            and self.time_to_first_result_ms is not None
            and self.network_ms is not None
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialise to a dict for ``meta["query_trace"]`` in QueryResult.

        Frontend fields are included as None when not yet populated so the
        frontend knows exactly which keys to fill in its telemetry ping.
        """
        return {
            # Backend terms (always present)
            "backend_compute_ms": round(self.backend_compute_ms, 3),
            "serialization_ms": round(self.serialization_ms, 3),
            "payload_bytes": self.payload_bytes,
            "result_count": self.result_count,
            # Frontend terms (None until telemetry ping arrives)
            "render_ms": self.render_ms,
            "time_to_first_result_ms": self.time_to_first_result_ms,
            "network_ms": self.network_ms,
            # Computed (None until frontend is complete)
            "end_to_end_ms": self.end_to_end_ms,
            "backend_total_ms": self.backend_total_ms,
            # Diagnostics
            "algo_family": self.algo_family,
            "query_id": self.query_id,
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_frontend_ping(cls, backend_dict: dict[str, Any], ping: dict[str, Any]) -> "QueryTrace":
        """
        Merge a frontend telemetry ping into an existing backend trace dict.

        Called when the frontend sends back:
          {
            "trace_id": <int>,
            "render_ms": <float>,
            "time_to_first_result_ms": <float>,
            "network_ms": <float>
          }

        Returns a new QueryTrace with all fields populated.  Does not mutate
        the backend_dict — the caller decides where to store the merged result.

        Parameters
        ----------
        backend_dict : dict
            The ``meta["query_trace"]`` dict from the original QueryResult.
        ping : dict
            The telemetry ping from the frontend.
        """
        trace = cls(
            backend_compute_ms=backend_dict.get("backend_compute_ms", 0.0),
            serialization_ms=backend_dict.get("serialization_ms", 0.0),
            payload_bytes=backend_dict.get("payload_bytes", 0),
            result_count=backend_dict.get("result_count", 0),
            algo_family=backend_dict.get("algo_family", ""),
            query_id=backend_dict.get("query_id", 0),
            trace_id=backend_dict.get("trace_id", 0),
        )
        trace.render_ms = float(ping["render_ms"])
        trace.time_to_first_result_ms = float(ping["time_to_first_result_ms"])
        trace.network_ms = float(ping["network_ms"])
        return trace


# ── Frontend trace (placeholder schema — not yet instrumented) ────────────────

@dataclass
class FrontendTrace:
    """
    Schema for the frontend telemetry ping.

    This dataclass is a placeholder that documents the contract the frontend
    must satisfy when it is instrumented.  The backend never instantiates this
    directly — it receives the ping as a plain dict and uses
    ``QueryTrace.from_frontend_ping()`` to merge it.

    Fields the frontend must measure and send back
    -----------------------------------------------
    trace_id                : copied from meta["query_trace"]["trace_id"] so
                              the backend can correlate the ping to the query.
    render_ms               : performance.now() at first paint minus
                              performance.now() at response receipt.
    time_to_first_result_ms : performance.now() at first result node visible
                              minus performance.now() at query dispatch.
    network_ms              : performance.now() at response receipt minus
                              performance.now() at fetch() call.
    """
    trace_id: int = 0
    render_ms: float = 0.0
    time_to_first_result_ms: float = 0.0
    network_ms: float = 0.0

    def to_ping(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "render_ms": round(self.render_ms, 3),
            "time_to_first_result_ms": round(self.time_to_first_result_ms, 3),
            "network_ms": round(self.network_ms, 3),
        }


# ── Builder functions (called by query_dispatcher.py) ────────────────────────

def build_trace(
    result: Any,
    payload_bytes: int,
    algo_family: str = "",
    query_id: int = 0,
) -> QueryTrace:
    """
    Build a QueryTrace from an AlgoResult immediately after the algorithm runs.

    Parameters
    ----------
    result : AlgoResult
        The primary algorithm result.  Uses result.time_ms for backend_compute_ms
        and len(result.result_ids) for result_count.
    payload_bytes : int
        From SearchAlgorithmRunner._payload_bytes() — already computed in
        run_family() so we don't recompute it here.
    algo_family : str
        "hnsw" / "scann" / "lsh" / "annoy" / "index"
    query_id : int
        Q-number 1–40.
    """
    return QueryTrace(
        backend_compute_ms=round(getattr(result, "time_ms", 0.0), 3),
        serialization_ms=0.0,          # filled by finalize_serialization()
        payload_bytes=payload_bytes,
        result_count=len(getattr(result, "result_ids", [])),
        algo_family=algo_family,
        query_id=query_id,
    )


def finalize_serialization(trace: QueryTrace, serialization_start_ms: float) -> None:
    """
    Stamp ``serialization_ms`` on an existing trace at the serialization boundary.

    Call this immediately after the response payload has been assembled
    (i.e. after ``_collect()`` and ``to_dict()`` in query_dispatcher.py) but
    before the response is written to the wire.

    Parameters
    ----------
    trace : QueryTrace
        The trace object built by build_trace().  Mutated in place.
    serialization_start_ms : float
        ``time.perf_counter() * 1000`` captured just before serialization began.
        Pass ``_serialization_start()`` from this module for convenience.
    """
    trace.serialization_ms = round(
        time.perf_counter() * 1000.0 - serialization_start_ms, 3
    )


def serialization_start() -> float:
    """
    Convenience function: capture a serialization start timestamp.

    Usage in query_dispatcher.py:
        from query_trace import build_trace, finalize_serialization, serialization_start

        t_serial = serialization_start()
        nodes, edges = self._collect(selected.result_ids, selected.result_edges)
        finalize_serialization(trace, t_serial)
    """
    return time.perf_counter() * 1000.0


# ── Trace ID counter ──────────────────────────────────────────────────────────

_trace_counter: int = 0


def _next_trace_id() -> int:
    """Monotonically increasing trace ID — not thread-safe, single-process only."""
    global _trace_counter
    _trace_counter += 1
    return _trace_counter
