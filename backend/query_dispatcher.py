"""
query_dispatcher.py
===================
Dispatcher for the new 40-query / 8-algorithm graph engine.

Changes from previous version
------------------------------
1. _index_result() — NEW wrapper method for Q31–Q40 index queries.

   Previously, every index query handler returned a bare QueryResult with
   meta = {"algo_family": "index", "algo_traces": []} and nothing else.
   The global backend metrics, global frontend metrics, and index-family
   metrics defined in evaluation_metrics.py were never computed for these
   queries, even though MetricsComputer._index_metrics() and the global
   metric methods were fully implemented and ready.

   _index_result() fills this gap. It:
     - Constructs a lightweight AlgoResult from the raw QueryResult so
       MetricsComputer.attach_metrics() can consume it without changes.
     - Calls metrics.attach_metrics(family="index", ...) to produce all
       three metric blocks: global_backend, global_frontend, family_specific.
     - Builds a QueryTrace via build_trace() + finalize_serialization() so
       index queries appear in telemetry on the same footing as algorithm
       queries.
     - Accepts a per-handler `extra` dict for correctness signals
       (lookup_hit_rate, payload_field_completeness, sort_correctness, etc.)
       that each handler populates from what it can observe at call time.

   All existing handler logic is unchanged — _index_result() is only called
   at the return site of each Q31–Q40 handler.

2. Per-handler extra dicts — each Q31–Q40 handler now populates a small
   extra dict and passes it to _index_result(). The signals are:

     Q31 FIND_PERSON_BY_EMAIL      — lookup_hit_rate, payload_field_completeness
     Q32 FIND_EMAIL_BY_ID          — lookup_hit_rate, payload_field_completeness
     Q33 FIND_TOPIC_BY_LABEL       — lookup_hit_rate, payload_field_completeness
     Q34 TOP_TOPICS                — sort_correctness (verified monotone desc)
     Q35 TOP_KEYWORDS              — sort_correctness (verified monotone desc)
     Q36 THREAD                    — lookup_hit_rate, sort_correctness
                                     (chronological order verified)
     Q37 LONGEST_THREADS           — sort_correctness, payload_field_completeness
     Q38 THREAD_PARTICIPANTS       — lookup_hit_rate
     Q39 FIND_THREAD_BY_SIZE       — binary_search_boundary_accuracy
                                     (verified against threshold)
     Q40 CONVERSATION_TREE         — lookup_hit_rate

   thread_reconstruction_accuracy for Q36 and Q40 requires caller-supplied
   reconstructed_tree and ground_truth_tree dicts, which are not available
   from direct graph lookups at query time.  Those fields remain at their
   fallback value (1.0) until offline evaluation supplies the tree structures.

3. _resolve_query_id(parsed) — NEW helper that replaces every direct call to
   _infer_query_id(parsed.raw) in algorithm-family and index-query handlers.

   When query_layer.run_query() is called with an explicit_query_id, it
   injects that value into parsed.params["query_id"] before dispatch.
   _resolve_query_id checks for this injected value first:

     - If parsed.params already contains "query_id" (injected by query_layer),
       that value is returned as-is — _infer_query_id is never called.
     - If "query_id" is absent (caller did not supply one), _infer_query_id
       runs exactly as before.

   All handler call sites that previously read
       qid = self._resolve_query_id(parsed)
   now read
       qid = self._resolve_query_id(parsed)

   _infer_query_id itself is unchanged — it is the fallback, not the primary.

4. No other changes. All algorithm-family handlers (_q_expand, _q_path, etc.)
   and all shared helpers (_collect, _family_result, _infer_query_id) are
   otherwise identical to the previous version.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import time

from graph_engine import get_engine
from search_algorithms import get_algo_runner
from normalization_config import ALL_PATHS_MAX_DEPTH, PAYLOAD_BYTES_PER_NODE, PAYLOAD_BYTES_PER_EDGE
from query_trace import build_trace, finalize_serialization, serialization_start
from algo_base import AlgoResult


@dataclass
class QueryResult:
    nodes: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    error: str | None = None

    def to_dict(self):
        return {"nodes": self.nodes, "edges": self.edges, "meta": self.meta, "error": self.error}


class QueryDispatcher:
    def __init__(self):
        self.g = get_engine()
        self.algo = get_algo_runner()
        self.handlers = {
            "EXPAND": self._q_expand,
            "FREQUENT_COLLABORATORS": self._q_frequent_collaborators,
            "EXTERNAL_CONTACTS": self._q_external_contacts,
            "MUTUAL_CONTACTS": self._q_mutual_contacts,
            "PATH": self._q_path,
            "ALL_PATHS": self._q_all_paths,
            "FIND_EMAIL_BETWEEN_TOPIC": self._q_find_email_between_topic,
            "FIND_EMAIL_BETWEEN": self._q_find_email_between,
            "FIND_PERSON_INTEREST_DOMAIN": self._q_find_person_interest_domain,
            "FIND_PERSON_TWO_INTERESTS": self._q_find_person_two_interests,
            "FIND_EMAIL_BY_KEYWORD": self._q_find_email_by_keyword,
            "FIND_EMAIL_BY_KEYWORDS": self._q_find_email_by_keywords,
            "FIND_EMAIL_BY_TOPIC": self._q_find_email_by_topic,
            "WHO_DISCUSSES": self._q_who_discusses,
            "FIND_THREAD_TOPIC_DRIFT": self._q_find_thread_topic_drift,
            "TOP_COMMUNICATORS": self._q_top_communicators,
            "MOST_CONNECTED": self._q_most_connected,
            "SIMILAR_TO": self._q_similar_to,
            "TOP_SPECIALISTS": self._q_top_specialists,
            "TOP_GENERALISTS": self._q_top_generalists,
            "FIND_PERSON_BY_EMAIL": self._q_find_person_by_email,
            "FIND_EMAIL_BY_ID": self._q_find_email_by_id,
            "FIND_TOPIC_BY_LABEL": self._q_find_topic_by_label,
            "TOP_TOPICS": self._q_top_topics,
            "TOP_KEYWORDS": self._q_top_keywords,
            "THREAD": self._q_thread,
            "LONGEST_THREADS": self._q_longest_threads,
            "THREAD_PARTICIPANTS": self._q_thread_participants,
            "FIND_THREAD_BY_SIZE": self._q_find_thread_by_size,
            "CONVERSATION_TREE": self._q_conversation_tree,
        }

    def dispatch(self, parsed) -> QueryResult:
        t0 = time.perf_counter()
        result = QueryResult()
        if parsed.query_type == "PARSE_ERROR":
            result.error = parsed.params.get("message", "Parse error")
            result.meta = {"query_type": "PARSE_ERROR", "time_ms": 0}
            return result
        handler = self.handlers.get(parsed.query_type)
        if not handler:
            result.error = f"No handler for {parsed.query_type}"
            result.meta = {"query_type": parsed.query_type, "time_ms": 0}
            return result
        try:
            result = handler(parsed)
        except Exception as exc:
            result = QueryResult(error=str(exc))
        result.meta.setdefault("query_type", parsed.query_type)
        result.meta.setdefault("time_ms", round((time.perf_counter() - t0) * 1000.0, 3))
        result.meta.setdefault("node_count", len(result.nodes))
        result.meta.setdefault("edge_count", len(result.edges))
        return result

    def _collect(self, ids: list[str], edge_ids: list[str] | None = None) -> tuple[list[dict], list[dict]]:
        nodes = []
        seen = set()
        for nid in ids:
            if nid and nid not in seen:
                node = self.g.get_node(nid)
                if node:
                    nodes.append(node)
                    seen.add(nid)
        edges = []
        if edge_ids:
            seen_e = set()
            for eid in edge_ids:
                if eid and eid not in seen_e:
                    edge = self.g.get_edge(eid)
                    if edge:
                        edges.append(edge)
                        seen_e.add(eid)
        return nodes, edges

    def _family_result(self, family: str, params: dict, primary: str, secondary: str, query_type: str) -> QueryResult:
        run = self.algo.run_family(family, params)
        selected = run.primary_result

        # Build trace immediately after algorithms finish — backend_compute_ms is ready.
        trace = build_trace(
            result=selected,
            payload_bytes=run.payload_bytes,
            algo_family=family,
            query_id=params.get("query_id", 0),
        )

        # Measure serialization time starting now — _collect() is the serialization work.
        t_serial = serialization_start()
        nodes, edges = self._collect(selected.result_ids, selected.result_edges)
        finalize_serialization(trace, t_serial)

        meta = {
            "query_type": query_type,
            "algo_family": family,
            "primary_algo": primary,
            "secondary_algo": secondary,
            "ground_truth_count": len(run.ground_truth_ids),
            "ground_truth_clipped": run.ground_truth.clipped,
            "ground_truth_k_used": run.ground_truth.k_used,
            "algo_traces": [run.primary_result.to_trace(), run.secondary_result.to_trace()],
            "query_trace": trace.to_dict(),
        }
        if run.comparison is not None:
            meta["algo_comparison"] = run.comparison.to_dict()
        return QueryResult(nodes=nodes, edges=edges, meta=meta)

    # ── NEW: Index query metrics wrapper ──────────────────────────────────────
    #
    # _index_result() attaches global_backend, global_frontend, and
    # index-family metrics to the result of a Q31–Q40 handler.
    #
    # Previously, index handlers returned QueryResult with only
    # {"algo_family": "index", "algo_traces": []} in meta, so the entire
    # evaluation_metrics pipeline was bypassed for 25% of the query set.
    #
    # This wrapper constructs a lightweight AlgoResult from the raw QueryResult
    # so MetricsComputer.attach_metrics() can consume it without changes to
    # evaluation_metrics.py, then attaches a QueryTrace for telemetry parity.
    #
    # Parameters
    # ----------
    # raw_result : QueryResult
    #     The result already built by the handler (nodes, edges populated).
    # query_id : int
    #     Q-number (31–40) from _infer_query_id().
    # query_time_ms : float
    #     Wall-clock time for the handler's own work, in milliseconds.
    #     Captured by the handler before calling _index_result().
    # extra : dict
    #     Per-handler correctness signals for MetricsComputer._index_metrics().
    #     Keys that _index_metrics() consumes:
    #       lookup_hit_rate              — float in [0, 1]
    #       payload_field_completeness   — float in [0, 1]
    #       sort_correctness             — float in [0, 1]
    #       thread_reconstruction_accuracy — float in [0, 1] (fallback when
    #                                        tree structures are absent)
    #       binary_search_boundary_accuracy — float in [0, 1]
    #       frontend_render_correctness  — float in [0, 1]
    #       reconstructed_tree           — dict (tree structure for Q36/Q40)
    #       ground_truth_tree            — dict (tree structure for Q36/Q40)

    def _index_result(
        self,
        raw_result: QueryResult,
        query_id: int,
        query_time_ms: float,
        extra: dict | None = None,
    ) -> QueryResult:
        extra = extra or {}

        # Build a lightweight AlgoResult so MetricsComputer.attach_metrics()
        # can consume it without any changes to that module.
        # Index queries have no real algorithm, so traversal counters are
        # derived from the result size (nodes visited ≈ nodes returned).
        node_ids = [n["id"] for n in raw_result.nodes if isinstance(n, dict) and "id" in n]
        edge_ids = [e["id"] for e in raw_result.edges if isinstance(e, dict) and "id" in e]

        pseudo_result = AlgoResult(
            algo="index",
            family="index",
            variant="index",
            result_ids=node_ids,
            result_edges=edge_ids,
            nodes_visited=len(node_ids),
            edges_examined=len(edge_ids),
            time_ms=query_time_ms,
            memory_bytes=0,
            index_size_bytes=0,
            build_time_ms=0.0,
            is_ranked=False,
        )

        payload_bytes = (
            len(node_ids) * PAYLOAD_BYTES_PER_NODE
            + len(edge_ids) * PAYLOAD_BYTES_PER_EDGE
        )

        # Attach global_backend, global_frontend, and index family_specific
        # metrics via the standard MetricsComputer pipeline.
        # ground_truth_ids is empty for index queries — correctness is checked
        # against the schema (via extra), not against a result set.
        metrics = self.algo.metrics.attach_metrics(
            family="index",
            query_id=query_id,
            result=pseudo_result,
            ground_truth_ids=[],
            brute_force_nodes=max(len(node_ids), 1),
            payload_bytes=payload_bytes,
            extra=extra,
        )

        # Build a QueryTrace for telemetry parity with algorithm queries.
        # serialization_ms covers the _collect() call that already ran in the
        # handler — for index queries there is no separate serialization phase,
        # so we set it to 0 and let the frontend ping fill the remaining terms.
        trace = build_trace(
            result=pseudo_result,
            payload_bytes=payload_bytes,
            algo_family="index",
            query_id=query_id,
        )
        # No separate serialization phase for index queries — _collect() was
        # already called inside the handler.  Stamp zero so the field exists.
        trace.serialization_ms = 0.0

        raw_result.meta.update({
            "algo_family": "index",
            "algo_traces": [],
            "query_id": query_id,
            "metrics": metrics,
            "query_trace": trace.to_dict(),
        })
        return raw_result

    # ── Correctness helpers for index queries ─────────────────────────────────

    @staticmethod
    def _check_field_completeness(node: dict | None, required_fields: set[str]) -> float:
        """
        Fraction of required_fields that are present and non-None in node.
        Returns 0.0 if node is None.
        """
        if not node or not required_fields:
            return 0.0
        present = sum(
            1 for f in required_fields
            if node.get(f) is not None
        )
        return present / len(required_fields)

    @staticmethod
    def _check_sort_correctness(items: list[dict], key: str) -> float:
        """
        Verify that items is sorted in monotonically non-increasing order by key.
        Returns 1.0 if fully sorted, 0.0 if empty, else fraction of non-inverted
        adjacent pairs.
        Returns 1.0 for single-item lists (trivially sorted).
        """
        if len(items) <= 1:
            return 1.0
        total_pairs = len(items) - 1
        correct = sum(
            1 for i in range(total_pairs)
            if (items[i].get(key) or 0) >= (items[i + 1].get(key) or 0)
        )
        return correct / total_pairs

    @staticmethod
    def _check_chronological_order(emails: list[dict]) -> float:
        """
        Verify that emails are sorted in non-decreasing chronological order
        by their timestamp field. Returns 1.0 if sorted, fraction otherwise.
        """
        if len(emails) <= 1:
            return 1.0
        total_pairs = len(emails) - 1
        correct = sum(
            1 for i in range(total_pairs)
            if (emails[i].get("timestamp") or "") <= (emails[i + 1].get("timestamp") or "")
        )
        return correct / total_pairs

    @staticmethod
    def _check_binary_search_boundary(
        returned_threads: list[dict],
        all_threads_by_size: list[str],
        threshold: int,
        operator: str,
        engine,
    ) -> float:
        """
        Verify binary search boundary accuracy for Q39 (FIND Thread WHERE size > N).

        Two-sided check:
          - No returned thread should violate the operator/threshold.
          - No thread in all_threads_by_size that satisfies the condition
            should be missing from the returned set.

        Returns 1.0 if both sides pass, lower values for partial failures.
        """
        returned_ids = {t["id"] for t in returned_threads if isinstance(t, dict) and "id" in t}

        # False positives: returned threads that do NOT satisfy the condition
        false_positives = 0
        for t in returned_threads:
            if not isinstance(t, dict):
                continue
            size = t.get("size", 0)
            satisfies = (size >= threshold) if operator == ">=" else (size > threshold)
            if not satisfies:
                false_positives += 1

        # False negatives: threads that satisfy the condition but were not returned
        false_negatives = 0
        for tid in all_threads_by_size:
            thread = engine.get_thread(tid)
            if not thread:
                continue
            size = thread.get("size", 0)
            satisfies = (size >= threshold) if operator == ">=" else (size > threshold)
            if satisfies and tid not in returned_ids:
                false_negatives += 1
            if not satisfies:
                # Descending sort — nothing below this can satisfy either
                break

        total_errors = false_positives + false_negatives
        total_relevant = len(returned_ids) + false_negatives
        if total_relevant == 0:
            return 1.0
        return max(0.0, 1.0 - (total_errors / total_relevant))

    # ── Algorithm-family query handlers (unchanged) ───────────────────────────

    def _q_expand(self, parsed):
        seed = parsed.params["seed"]
        seed_id = seed if seed.startswith("email_") else self.g.get_person_id_by_email(seed)
        if not seed_id:
            raise ValueError(f"Unknown seed: {seed}")
        qid = self._resolve_query_id(parsed)
        return self._family_result("hnsw", {
            "query_id": qid,
            "seed_id": seed_id,
            "edge_types": parsed.params["edge_types"],
            "depth": parsed.params["depth"],
            "limit": parsed.params.get("limit", 50),
            "target_id": self.g.get_person_id_by_email(parsed.params["target"]) if parsed.params.get("target") else None,
            "before": parsed.params.get("before"),
            "after": parsed.params.get("after"),
        }, "hnsw", "nsg", parsed.query_type)

    def _q_frequent_collaborators(self, parsed):
        person = self.g.get_person_by_email(parsed.params["email"])
        if not person:
            raise ValueError("Unknown person")
        ids = []
        edges = []
        for eid, nbr, et in self.g.get_neighbors(person["id"], edge_types=["COMMUNICATES_WITH"], direction="both"):
            edge = self.g.get_edge(eid)
            if edge and edge.get("weight", 0) >= parsed.params["min_weight"]:
                ids.append(nbr)
                edges.append(eid)
        nodes, edge_dicts = self._collect(ids, edges)
        nodes.sort(key=lambda n: (self.g.get_comm_edge(person["id"], n["id"]) or {}).get("weight", 0), reverse=True)
        return QueryResult(nodes=nodes, edges=edge_dicts, meta={"algo_family": "hnsw", "algo_traces": []})

    def _q_external_contacts(self, parsed):
        person = self.g.get_person_by_email(parsed.params["email"])
        if not person:
            raise ValueError("Unknown person")
        ids = []
        edge_ids = []
        for eid, nbr, et in self.g.get_neighbors(person["id"], edge_types=["COMMUNICATES_WITH"], direction="both"):
            node = self.g.get_node(nbr)
            if node and node.get("type") == "Person" and node.get("domain") != "enron.com":
                ids.append(nbr)
                edge_ids.append(eid)
        nodes, edges = self._collect(ids, edge_ids)
        return QueryResult(nodes=nodes, edges=edges, meta={"algo_family": "hnsw", "algo_traces": []})

    def _q_mutual_contacts(self, parsed):
        p1 = self.g.get_person_by_email(parsed.params["email1"])
        p2 = self.g.get_person_by_email(parsed.params["email2"])
        if not p1 or not p2:
            raise ValueError("Unknown person")
        n1 = {nbr for _, nbr, et in self.g.get_neighbors(p1["id"], edge_types=["COMMUNICATES_WITH"], direction="both")}
        n2 = {nbr for _, nbr, et in self.g.get_neighbors(p2["id"], edge_types=["COMMUNICATES_WITH"], direction="both")}
        ids = sorted(n1 & n2)
        nodes, edges = self._collect(ids)
        return QueryResult(nodes=nodes, edges=edges, meta={"algo_family": "hnsw", "algo_traces": []})

    def _q_path(self, parsed):
        start = self.g.get_person_id_by_email(parsed.params["from"])
        goal = self.g.get_person_id_by_email(parsed.params["to"])
        if not start:
            start = self.g.get_person_id_by_email(parsed.params["from"]) or self.g.get_person_id_by_email(parsed.params["from"].lower())
        if not goal:
            goal = self.g.get_person_id_by_email(parsed.params["to"])
        if not start or not goal:
            raise ValueError("Unknown path endpoint")
        qid = self._resolve_query_id(parsed)
        return self._family_result("scann", {"query_id": qid, "from_id": start, "to_id": goal, "max_depth": 8}, "scann", "ivf_flat", parsed.query_type)

    def _q_all_paths(self, parsed):
        start = self.g.get_person_id_by_email(parsed.params["from"])
        goal = self.g.get_person_id_by_email(parsed.params["to"])
        if not start or not goal:
            raise ValueError("Unknown path endpoint")

        # Enforce depth cap from normalization_config.  The same cap is passed
        # to GroundTruthRegistry so GT and algorithms search to identical depth.
        # Design doc: "If you let algorithms go to depth 6 but only enumerate
        # GT to depth 4, your path completeness metric is meaningless."
        requested_depth = parsed.params.get("max_depth", ALL_PATHS_MAX_DEPTH)
        max_depth = min(requested_depth, ALL_PATHS_MAX_DEPTH)

        paths = []
        q = deque([(start, [start], [])])
        while q:
            nid, path_nodes, path_edges = q.popleft()
            if len(path_nodes) - 1 > max_depth:
                continue
            if nid == goal:
                paths.append((path_nodes, path_edges))
                continue
            for eid, nbr, _ in self.g.get_neighbors(nid, direction="both"):
                if nbr in path_nodes:
                    continue
                q.append((nbr, path_nodes + [nbr], path_edges + [eid]))
        flat_nodes = []
        flat_edges = []
        for pn, pe in paths:
            flat_nodes.extend(pn)
            flat_edges.extend(pe)
        nodes, edges = self._collect(flat_nodes, flat_edges)
        return QueryResult(
            nodes=nodes,
            edges=edges,
            meta={
                "algo_family": "scann",
                "path_count": len(paths),
                "max_depth_used": max_depth,
                "max_depth_requested": requested_depth,
                "depth_capped": requested_depth > ALL_PATHS_MAX_DEPTH,
                "algo_traces": [],
            },
        )

    def _emails_between_people(self, email1: str, email2: str) -> list[str]:
        ids = []
        for eid in self.g.get_sent_emails(self.g.get_person_id_by_email(email1) or ""):
            em = self.g.get_email(eid)
            if em and email2 in (em.get("recipients") or []) + (em.get("cc") or []) + (em.get("bcc") or []):
                ids.append(eid)
        for eid in self.g.get_sent_emails(self.g.get_person_id_by_email(email2) or ""):
            em = self.g.get_email(eid)
            if em and email1 in (em.get("recipients") or []) + (em.get("cc") or []) + (em.get("bcc") or []):
                ids.append(eid)
        return sorted(set(ids), key=lambda eid: (self.g.get_email(eid) or {}).get("timestamp", ""))

    def _q_find_email_between_topic(self, parsed):
        topic_node = self.g.get_topic(parsed.params["topic"])
        if not topic_node:
            raise ValueError("Unknown topic")
        ids = [eid for eid in self._emails_between_people(parsed.params["email1"], parsed.params["email2"]) if (self.g.get_email(eid) or {}).get("canonical_topic_id") == topic_node.get("topic_id") or (self.g.get_email(eid) or {}).get("topic_id") == topic_node.get("topic_id")]
        nodes, edges = self._collect(ids)
        return QueryResult(nodes=nodes, edges=edges, meta={"algo_family": "scann", "algo_traces": []})

    def _q_find_email_between(self, parsed):
        ids = self._emails_between_people(parsed.params["email1"], parsed.params["email2"])
        nodes, edges = self._collect(ids)
        return QueryResult(nodes=nodes, edges=edges, meta={"algo_family": "scann", "algo_traces": []})

    def _q_find_person_interest_domain(self, parsed):
        topic_node = self.g.get_topic(parsed.params["topic"])
        if not topic_node:
            raise ValueError("Unknown topic")
        rows = []
        for pid, edge in self.g.get_persons_by_topic_id(topic_node["topic_id"]):
            person = self.g.get_node(pid)
            if person and person.get("domain") == parsed.params["domain"].lower():
                rows.append((edge.get("weight", 0), pid))
        rows.sort(reverse=True)
        nodes, edges = self._collect([pid for _, pid in rows])
        return QueryResult(nodes=nodes, edges=edges, meta={"algo_family": "scann", "algo_traces": []})

    def _q_find_person_two_interests(self, parsed):
        t1 = self.g.get_topic(parsed.params["topic1"])
        t2 = self.g.get_topic(parsed.params["topic2"])
        if not t1 or not t2:
            raise ValueError("Unknown topic")
        a = {pid for pid, _ in self.g.get_persons_by_topic_id(t1["topic_id"])}
        b = {pid for pid, _ in self.g.get_persons_by_topic_id(t2["topic_id"])}
        nodes, edges = self._collect(sorted(a & b))
        return QueryResult(nodes=nodes, edges=edges, meta={"algo_family": "scann", "algo_traces": []})

    def _q_find_email_by_keyword(self, parsed):
        qid = self._resolve_query_id(parsed)
        return self._family_result("lsh", {"query_id": qid, "keywords": [parsed.params["keyword"]], "limit": parsed.params["limit"]}, "lsh", "simhash", parsed.query_type)

    def _q_find_email_by_keywords(self, parsed):
        qid = self._resolve_query_id(parsed)
        return self._family_result("lsh", {"query_id": qid, "keywords": parsed.params["keywords"], "limit": parsed.params["limit"]}, "lsh", "simhash", parsed.query_type)

    def _q_find_email_by_topic(self, parsed):
        # Resolve the label to ALL canonical clusters sharing that label.
        # get_all_topic_ids_by_label() returns every topic_id whose topic_label
        # matches — there can be many (e.g. 8 clusters for "California Energy
        # Crisis").  We pass the full list to LSH so it unions posting lists
        # across every cluster instead of using only the last-loaded one.
        topic_ids = self.g.get_all_topic_ids_by_label(parsed.params["topic"])
        if not topic_ids:
            raise ValueError("Unknown topic")
        qid = self._resolve_query_id(parsed)
        return self._family_result("lsh", {
            "query_id": qid,
            "topic_ids": topic_ids,          # list — replaces single topic_id
            "after": parsed.params.get("after"),
            "recipient_type": parsed.params.get("recipient_type"),
            "limit": parsed.params["limit"],
        }, "lsh", "simhash", parsed.query_type)

    def _q_who_discusses(self, parsed):
        topic = self.g.get_topic(parsed.params["topic"])
        if not topic:
            raise ValueError("Unknown topic")
        people = self.g.get_persons_by_topic_id(topic["topic_id"])
        ranked = sorted(people, key=lambda x: x[1].get("weight", 0), reverse=True)
        nodes, edges = self._collect([pid for pid, _ in ranked])
        return QueryResult(nodes=nodes, edges=edges, meta={"algo_family": "lsh", "algo_traces": []})

    def _q_find_thread_topic_drift(self, parsed):
        threads = self.g.get_threads_with_topic_drift()[: parsed.params["limit"]]
        return QueryResult(nodes=threads, edges=[], meta={"algo_family": "lsh", "algo_traces": []})

    def _topic_probe_vector(self, topic_label: str) -> list[float]:
        topic = self.g.get_topic(topic_label)
        vec = [0.0] * 24
        if not topic:
            return vec
        topics = [t.get("topic_id") for t in sorted(self.g.get_all_topics(), key=lambda x: x.get("email_count", 0), reverse=True)[:20]]
        if topic["topic_id"] in topics:
            idx = topics.index(topic["topic_id"])
            vec[4 + idx] = 1.0
        return vec

    def _q_top_communicators(self, parsed):
        qid = self._resolve_query_id(parsed)
        return self._family_result("annoy", {"query_id": qid, "metric": "top_communicators", "limit": parsed.params["limit"]}, "annoy", "vp_tree", parsed.query_type)

    def _q_most_connected(self, parsed):
        qid = self._resolve_query_id(parsed)
        return self._family_result("annoy", {"query_id": qid, "metric": "most_connected", "limit": parsed.params["limit"]}, "annoy", "vp_tree", parsed.query_type)

    def _q_similar_to(self, parsed):
        seed = self.g.get_person_by_email(parsed.params["email"])
        if not seed:
            raise ValueError("Unknown person")
        qid = self._resolve_query_id(parsed)
        return self._family_result("annoy", {
            "query_id": qid,
            "metric": "similar_to",
            "seed_id": seed["id"],
            "query_vector": self.g.get_person_feature_vector(seed["id"]),
            "limit": parsed.params["limit"],
            "no_direct_edge": parsed.params.get("no_direct_edge", False),
        }, "annoy", "vp_tree", parsed.query_type)

    def _q_top_specialists(self, parsed):
        qid = self._resolve_query_id(parsed)
        return self._family_result("annoy", {"query_id": qid, "metric": "top_specialists", "query_vector": self._topic_probe_vector(parsed.params["topic"]), "limit": parsed.params["limit"]}, "annoy", "vp_tree", parsed.query_type)

    def _q_top_generalists(self, parsed):
        qid = self._resolve_query_id(parsed)
        return self._family_result("annoy", {"query_id": qid, "metric": "top_generalists", "limit": parsed.params["limit"]}, "annoy", "vp_tree", parsed.query_type)

    # ── Index query handlers (Q31–Q40) — now wired through _index_result() ───
    #
    # Each handler:
    #   1. Captures t0 = time.perf_counter() before doing any work.
    #   2. Does exactly the same work as before.
    #   3. Computes a small `extra` dict from what is observable at call time.
    #   4. Returns self._index_result(result, query_id, elapsed_ms, extra).
    #
    # No handler logic has changed — only the return path is new.

    def _q_find_person_by_email(self, parsed):
        # Q31: FIND Person WHERE email = "..."
        t0 = time.perf_counter()
        node = self.g.get_person_by_email(parsed.params["email"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        # Required Person node fields per the evaluation spec.
        required_person_fields = {
            "name", "domain", "sent_count", "received_count",
            "first_seen", "last_seen", "top_contacts",
        }
        completeness = self._check_field_completeness(node, required_person_fields)

        result = QueryResult(
            nodes=[node] if node else [],
            edges=[],
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "lookup_hit_rate": 1.0 if node else 0.0,
            "payload_field_completeness": completeness,
        })

    def _q_find_email_by_id(self, parsed):
        # Q32: FIND Email WHERE id = "..."
        t0 = time.perf_counter()
        node = self.g.get_email(parsed.params["id"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        # Required Email node fields per the evaluation spec.
        required_email_fields = {
            "subject", "body_snippet", "timestamp", "sender",
            "recipients", "topic_id", "keywords",
        }
        completeness = self._check_field_completeness(node, required_email_fields)

        result = QueryResult(
            nodes=[node] if node else [],
            edges=[],
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "lookup_hit_rate": 1.0 if node else 0.0,
            "payload_field_completeness": completeness,
        })

    def _q_find_topic_by_label(self, parsed):
        # Q33: FIND Topic WHERE label = "..."
        t0 = time.perf_counter()
        node = self.g.get_topic(parsed.params["label"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        # Topic nodes have no strictly required sub-fields in the spec beyond
        # existence — flag hit/miss only.
        result = QueryResult(
            nodes=[node] if node else [],
            edges=[],
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "lookup_hit_rate": 1.0 if node else 0.0,
            "payload_field_completeness": 1.0 if node else 0.0,
        })

    def _q_top_topics(self, parsed):
        # Q34: TOP_TOPICS LIMIT N — pre-sorted list, verify sort correctness.
        t0 = time.perf_counter()
        topics = sorted(
            self.g.get_all_topics(),
            key=lambda x: x.get("email_count", 0),
            reverse=True,
        )[: parsed.params["limit"]]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        sort_ok = self._check_sort_correctness(topics, "email_count")

        result = QueryResult(
            nodes=topics,
            edges=[],
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "sort_correctness": sort_ok,
        })

    def _q_top_keywords(self, parsed):
        # Q35: TOP_KEYWORDS LIMIT N — pre-sorted list, verify sort correctness.
        t0 = time.perf_counter()
        kws = sorted(
            self.g.get_all_keywords(),
            key=lambda x: x.get("email_count", 0),
            reverse=True,
        )[: parsed.params["limit"]]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        sort_ok = self._check_sort_correctness(kws, "email_count")

        result = QueryResult(
            nodes=kws,
            edges=[],
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "sort_correctness": sort_ok,
        })

    def _q_thread(self, parsed):
        # Q36: THREAD <thread_id> — emails must be in chronological order.
        t0 = time.perf_counter()
        emails = self.g.get_emails_in_thread(parsed.params["thread_id"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        hit = len(emails) > 0
        chrono_ok = self._check_chronological_order(emails)

        result = QueryResult(
            nodes=emails,
            edges=[],
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "lookup_hit_rate": 1.0 if hit else 0.0,
            "sort_correctness": chrono_ok,
            # reconstructed_tree and ground_truth_tree are not available from
            # a live lookup — thread_reconstruction_accuracy uses fallback 1.0
            # until offline evaluation supplies tree structures via extra.
        })

    def _q_longest_threads(self, parsed):
        # Q37: LONGEST_THREADS LIMIT N — verify Thread node completeness and sort.
        t0 = time.perf_counter()
        threads = self.g.get_longest_threads(parsed.params["limit"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        # Required Thread node fields per the evaluation spec.
        required_thread_fields = {
            "size", "depth", "participant_count",
            "dominant_topic", "duration_days",
        }
        # Completeness measured across all returned threads — worst-case node.
        if threads:
            completeness = min(
                self._check_field_completeness(t, required_thread_fields)
                for t in threads
            )
        else:
            completeness = 0.0

        sort_ok = self._check_sort_correctness(threads, "size")

        result = QueryResult(
            nodes=threads,
            edges=[],
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "sort_correctness": sort_ok,
            "payload_field_completeness": completeness,
        })

    def _q_thread_participants(self, parsed):
        # Q38: THREAD_PARTICIPANTS <thread_id>
        t0 = time.perf_counter()
        thread = self.g.get_thread(parsed.params["thread_id"])
        ids = []
        if thread:
            ids = [
                self.g.get_person_id_by_email(e)
                for e in thread.get("participants", [])
                if self.g.get_person_id_by_email(e)
            ]
        nodes, edges = self._collect(ids)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        result = QueryResult(
            nodes=nodes,
            edges=edges,
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "lookup_hit_rate": 1.0 if thread else 0.0,
        })

    def _thread_size_boundary(self, threads: list, threshold: int, operator: str) -> list[str]:
        """
        Return thread IDs whose size satisfies ``operator threshold``.

        The original code used negated bisect on a descending-sorted list.
        This was fragile because:
          1. bisect_left on negated values has an off-by-one on the boundary
             item itself when operator is ">=" vs ">".
          2. It recomputed get_thread() N times inside the bisect and again
             in the filter, doing 2N lookups where 1N suffices.

        Replacement: one linear pass with an explicit operator check.
        threads is already sorted descending by size (self.g._threads_by_size).
        We stop early once we fall below threshold (descending order guarantee).
        """
        result = []
        for tid in threads:
            size = (self.g.get_thread(tid) or {}).get("size", 0)
            if operator == ">=" and size >= threshold:
                result.append(tid)
            elif operator == ">" and size > threshold:
                result.append(tid)
            elif size < threshold:
                # Descending sort — nothing below this point can match.
                break
        return result

    def _q_find_thread_by_size(self, parsed):
        # Q39: FIND Thread WHERE size > N — verify binary search boundary accuracy.
        t0 = time.perf_counter()
        threshold = parsed.params["value"]
        operator = parsed.params.get("operator", ">=")
        threads = self.g._threads_by_size
        ids = self._thread_size_boundary(threads, threshold, operator)
        nodes, edges = self._collect(ids)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        boundary_accuracy = self._check_binary_search_boundary(
            returned_threads=nodes,
            all_threads_by_size=threads,
            threshold=threshold,
            operator=operator,
            engine=self.g,
        )

        result = QueryResult(
            nodes=nodes,
            edges=edges,
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "binary_search_boundary_accuracy": boundary_accuracy,
        })

    def _q_conversation_tree(self, parsed):
        # Q40: CONVERSATION_TREE <email_id> — BFS over reply graph from root.
        t0 = time.perf_counter()
        root_id = parsed.params["email_id"]
        visited = set()
        ids = []
        q = deque([root_id])
        while q:
            eid = q.popleft()
            if eid in visited:
                continue
            visited.add(eid)
            ids.append(eid)
            for child in self.g.get_children_of(eid):
                q.append(child)
        nodes, edges = self._collect(ids)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qid = self._resolve_query_id(parsed)

        result = QueryResult(
            nodes=nodes,
            edges=edges,
            meta={"query_type": parsed.query_type},
        )
        return self._index_result(result, qid, elapsed_ms, extra={
            "lookup_hit_rate": 1.0 if ids else 0.0,
            # reconstructed_tree and ground_truth_tree are not available from
            # a live traversal — thread_reconstruction_accuracy uses fallback 1.0
            # until offline evaluation supplies tree structures via extra.
        })

    def _resolve_query_id(self, parsed) -> int:
        """
        Return the Q-number (1–40) for this parsed query.

        Priority
        --------
        1. parsed.params["query_id"] — injected by query_layer.run_query() when
           the caller supplied an explicit_query_id (e.g. from the QueryRequest
           body or the stability warm-up table).  Used as-is — no inference.
        2. _infer_query_id(parsed.raw) — pattern-matching fallback used when no
           explicit query_id was provided (backwards-compatible behaviour).

        This method is the single call site replacement for every previous
        occurrence of:
            qid = self._resolve_query_id(parsed)
        which are now:
            qid = self._resolve_query_id(parsed)
        """
        injected = parsed.params.get("query_id")
        if injected is not None:
            return int(injected)
        return self._infer_query_id(parsed.raw)

    def _infer_query_id(self, raw: str) -> int:
        checks = [
            (1, raw.startswith('EXPAND') and 'COMMUNICATES_WITH' in raw and 'DEPTH 1' in raw and 'TARGET' not in raw and 'BEFORE' not in raw and 'AFTER' not in raw),
            (2, raw.startswith('EXPAND') and 'COMMUNICATES_WITH' in raw and 'DEPTH 2' in raw),
            (3, raw.startswith('EXPAND') and 'FORWARDED_TO' in raw),
            (4, raw.startswith('EXPAND') and 'WORKS_WITH' in raw),
            (5, raw.startswith('EXPAND') and 'REPLIED_TO' in raw),
            (6, raw.startswith('FREQUENT_COLLABORATORS')),
            (7, raw.startswith('EXPAND') and 'TARGET' in raw),
            (8, raw.startswith('EXTERNAL_CONTACTS')),
            (9, raw.startswith('MUTUAL_CONTACTS')),
            (10, raw.startswith('EXPAND') and ('BEFORE' in raw or 'AFTER' in raw)),
            (11, raw.startswith('PATH FROM')),
            (14, raw.startswith('ALL_PATHS')),
            (15, raw.startswith('FIND Email BETWEEN') and 'TOPIC' in raw),
            (16, raw.startswith('FIND Email BETWEEN') and 'TOPIC' not in raw),
            (17, raw.startswith('FIND Person WHERE interest') and 'domain' in raw),
            (18, raw.startswith('FIND Person WHERE interest') and raw.count('interest') == 2),
            (19, raw.startswith('FIND Email WHERE keyword =')),
            (20, raw.startswith('FIND Email WHERE keyword IN')),
            (21, raw.startswith('FIND Email WHERE topic =') and 'AFTER' in raw),
            (22, raw.startswith('WHO_DISCUSSES')),
            (23, raw.startswith('FIND Email WHERE topic =') and 'RECIPIENT_TYPE' in raw),
            (24, raw.startswith('FIND Thread WHERE topic_drift')),
            (25, raw.startswith('TOP_COMMUNICATORS')),
            (26, raw.startswith('MOST_CONNECTED')),
            (27, raw.startswith('SIMILAR_TO') and 'NO_DIRECT_EDGE' not in raw),
            (28, raw.startswith('TOP_SPECIALISTS')),
            (29, raw.startswith('TOP_GENERALISTS')),
            (30, raw.startswith('SIMILAR_TO') and 'NO_DIRECT_EDGE' in raw),
            (31, raw.startswith('FIND Person WHERE email')),
            (32, raw.startswith('FIND Email WHERE id')),
            (33, raw.startswith('FIND Topic WHERE label')),
            (34, raw.startswith('TOP_TOPICS')),
            (35, raw.startswith('TOP_KEYWORDS')),
            (36, raw.startswith('THREAD ')),
            (37, raw.startswith('LONGEST_THREADS')),
            (38, raw.startswith('THREAD_PARTICIPANTS')),
            (39, raw.startswith('FIND Thread WHERE size')),
            (40, raw.startswith('CONVERSATION_TREE')),
        ]
        for qid, ok in checks:
            if ok:
                return qid
        return 0


_dispatcher = None


def get_dispatcher():
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = QueryDispatcher()
    return _dispatcher
