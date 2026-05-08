"""
query_layer.py
==============
Stage 3 — Public entry point  (v2 · 40 queries · 8 algorithms)

This is the ONLY file that Stage 5 (api.py) needs to import.
It wires together query_parser.py and query_dispatcher.py and exposes
a single function:

    run_query(raw_string, explicit_query_id=None) → dict

Changes from previous version
------------------------------
run_query now accepts an optional explicit_query_id parameter.

When explicit_query_id is supplied (an int in 1–40), it is attached to the
parsed query's params dict under the key "query_id" before dispatch.
The dispatcher then uses it directly, skipping _infer_query_id entirely.

When explicit_query_id is None (the default), behaviour is identical to the
previous version — the dispatcher calls _infer_query_id(raw) as before.

This change has two callers:
  1. POST /query endpoint in main.py — passes body.query_id (may be None).
  2. The stability warm-up background thread in main.py — always passes the
     correct Q-number so metrics are attributed to the right slot.

No other logic in this file has changed.

RETURN SCHEMA
-------------
Every call returns a dict with exactly four keys:

    result["nodes"]  → list[dict]   — node dicts ready for the canvas
    result["edges"]  → list[dict]   — edge dicts ready for the canvas
    result["meta"]   → dict         — timing, counts, algorithm traces
    result["error"]  → str | None   — None on success, message on failure

The function NEVER raises. On any failure it returns {"error": "...", ...}.

QUERY FAMILIES (40 total)
--------------------------
HNSW family  (Q1–Q10)  — neighbor traversal, depth 1-3
  Q1   EXPAND <email> DEPTH 1 EDGE_TYPE COMMUNICATES_WITH
  Q2   EXPAND <email> DEPTH 2 EDGE_TYPE COMMUNICATES_WITH LIMIT <n>
  Q3   EXPAND <email> DEPTH 2 EDGE_TYPE FORWARDED_TO
  Q4   EXPAND <email> DEPTH 1 EDGE_TYPE WORKS_WITH
  Q5   EXPAND <email_id> EDGE_TYPE REPLIED_TO DEPTH 3
  Q6   FREQUENT_COLLABORATORS <email> MIN_WEIGHT <n>
  Q7   EXPAND <email> DEPTH 1 EDGE_TYPE COMMUNICATES_WITH TARGET <email>
  Q8   EXTERNAL_CONTACTS <email>
  Q9   MUTUAL_CONTACTS <email> <email>
    Q10  RECEIVED_EMAILS <email> LIMIT <n>
  Q10  EXPAND <email> DEPTH 1 EDGE_TYPE COMMUNICATES_WITH BEFORE/AFTER <date>

ScaNN family  (Q11–Q18)  — path + cluster
  Q11  PATH FROM <email> TO <email>
  Q12  PATH FROM <email> TO <email>          (bridge routing)
  Q13  PATH FROM <email> TO <email>          (cross-domain)
  Q14  ALL_PATHS <email> <email> MAX_DEPTH <n>
  Q15  FIND Email BETWEEN <email> AND <email> TOPIC <topic>
  Q16  FIND Email BETWEEN <email> AND <email>
  Q17  FIND Person WHERE interest = <topic> AND domain = <domain>
  Q18  FIND Person WHERE interest = <t1> AND interest = <t2>

LSH family  (Q19–Q24)  — content / fingerprint
  Q19  FIND Email WHERE keyword = <kw> LIMIT <n>
  Q20  FIND Email WHERE keyword IN [<kw1>, ...] LIMIT <n>
  Q21  FIND Email WHERE topic = <topic> AFTER <date> LIMIT <n>
  Q22  WHO_DISCUSSES <topic>
  Q23  FIND Email WHERE topic = <topic> RECIPIENT_TYPE external LIMIT <n>
  Q24  FIND Thread WHERE topic_drift = true LIMIT <n>

Annoy family  (Q25–Q30)  — vector similarity
  Q25  TOP_COMMUNICATORS LIMIT <n>
  Q26  MOST_CONNECTED LIMIT <n>
  Q27  SIMILAR_TO <email> LIMIT <n>
  Q28  TOP_SPECIALISTS <topic> LIMIT <n>
  Q29  TOP_GENERALISTS LIMIT <n>
  Q30  SIMILAR_TO <email> LIMIT <n> NO_DIRECT_EDGE

Index-only  (Q31–Q40)  — instant hash/sorted-list lookups
  Q31  FIND Person WHERE email = <email>
  Q32  FIND Email WHERE id = <id>
  Q33  FIND Topic WHERE label = <label>
  Q34  TOP_TOPICS LIMIT <n>
  Q35  TOP_KEYWORDS LIMIT <n>
  Q36  THREAD <thread_id>
  Q37  LONGEST_THREADS LIMIT <n>
  Q38  THREAD_PARTICIPANTS <thread_id>
  Q39  FIND Thread WHERE size > <n>
  Q40  CONVERSATION_TREE <email_id>

ALGORITHM MAP
-------------
Two implementations compete on every traversal query.
The dispatcher calls both, records per-algorithm timing + counts,
and returns both result sets in meta["algo_traces"].

  HNSW family  → HNSW  vs  NSG
  ScaNN family → ScaNN vs IVF-Flat
  LSH family   → LSH   vs  SimHash
  Annoy family → Annoy vs  VP-Tree
  Index-only   → single path, no algo competition

HOW IT CONNECTS TO STAGE 2
---------------------------
query_layer
  → query_dispatcher   (Stage 3b)
      → graph_engine   (Stage 2, via get_engine())
      → search_algorithms (Stage 4, via get_algo_runner())

The engine and algo runner are singletons loaded once at first call.
All subsequent queries reuse the same in-memory instances.

HOW IT CONNECTS TO STAGE 5
---------------------------
Stage 5 (api.py) does:

    from query_layer import run_query

    @app.post("/query")
    def query_endpoint(body: QueryRequest):
        return run_query(body.query, explicit_query_id=body.query_id)

SMOKE TEST
----------
Run this file directly to exercise all 40 query types:

    python query_layer.py

Each test prints: query label, status (✓/✗), node count, edge count, time.
"""

from query_parser     import QueryParser
from query_dispatcher import get_dispatcher

# ── Module-level singletons (created once, reused across all calls) ───────────
_parser     = QueryParser()
_dispatcher = None   # lazy — built on first call (triggers engine + algo load)


def run_query(raw: str, explicit_query_id: int | None = None) -> dict:
    """
    Parse and execute a raw query string from the UI.

    Args:
        raw:  The raw query string, e.g.
              'EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH'

        explicit_query_id:  Optional Q-number (1–40).  When provided, it is
              injected into the parsed query's params under "query_id" before
              dispatch, bypassing _infer_query_id pattern matching entirely.
              When None (the default), _infer_query_id runs as before.

    Returns:
        dict with keys: nodes, edges, meta, error.
        Always returns a dict — never raises.

    Meta fields always present:
        time_ms          int       — wall-clock ms for the full dispatch
        node_count       int       — len(result["nodes"])
        edge_count       int       — len(result["edges"])
        query_type       str       — parsed query type constant
        algo_family      str       — "hnsw"|"scann"|"lsh"|"annoy"|"index"
        algo_traces      list[dict] — per-algorithm timing + node count
                                      (empty for index-only queries)
    """
    global _dispatcher

    # ── 1. Parse ──────────────────────────────────────────────────────────────
    parsed = _parser.parse(raw)

    # ── 2. Inject explicit query_id when supplied ─────────────────────────────
    # When the caller knows the correct Q-number (e.g. from the QueryRequest
    # body or the stability warm-up table), inject it into params now so the
    # dispatcher uses it directly instead of running _infer_query_id.
    # This eliminates metric attribution errors when two query patterns share
    # keyword prefixes (e.g. Q11/Q12/Q13 all start with "PATH FROM ...").
    if explicit_query_id is not None:
        parsed.params["query_id"] = explicit_query_id

    # ── 3. Lazy-load dispatcher (triggers engine + algo runner on first call) ─
    if _dispatcher is None:
        _dispatcher = get_dispatcher()

    # ── 4. Dispatch ───────────────────────────────────────────────────────────
    result = _dispatcher.dispatch(parsed)
    return result.to_dict()


# ══════════════════════════════════════════════════════════════════════════════
# Smoke tests — run directly:  python query_layer.py
# Exercises all 40 query types against the live engine.
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import json

    print("\n" + "═" * 74)
    print("  Stage 3 Smoke Tests — 40 queries / 8 algorithms")
    print("═" * 74)

    # ── Pull live fixtures from the engine ────────────────────────────────────
    from graph_engine import get_engine
    g = get_engine()

    top_persons   = g.get_top_senders(5)
    test_email    = top_persons[0]["email"] if top_persons else "ken.lay@enron.com"
    test_email2   = top_persons[1]["email"] if len(top_persons) > 1 \
                    else "jeff.skilling@enron.com"
    test_email3   = top_persons[2]["email"] if len(top_persons) > 2 \
                    else "andrew.fastow@enron.com"
    test_email4   = top_persons[3]["email"] if len(top_persons) > 3 \
                    else "sherron.watkins@enron.com"

    top_threads   = g.get_longest_threads(1)
    test_thread   = top_threads[0]["id"] if top_threads else "thread_abc123"

    pid           = g.get_person_id_by_email(test_email) or ""
    sent_ids      = g.get_sent_emails(pid) if pid else []
    test_email_id = sent_ids[0] if sent_ids else "email_abc123"

    topics        = list(g.topic_index.keys())
    test_topic    = topics[0] if topics else "california energy crisis"
    test_topic2   = topics[1] if len(topics) > 1 else "bankruptcy"

    keywords      = list(g.keyword_index.keys())
    test_keyword  = keywords[0] if keywords else "bankruptcy"
    test_keyword2 = keywords[1] if len(keywords) > 1 else "documents"
    test_keyword3 = keywords[2] if len(keywords) > 2 else "auditors"

    # Canonical-label form (first char uppercased) for queries that expect it
    test_topic_display  = test_topic.title()
    test_topic2_display = test_topic2.title()

    print(f"\n  Test fixtures:")
    print(f"    person 1   : {test_email}")
    print(f"    person 2   : {test_email2}")
    print(f"    person 3   : {test_email3}")
    print(f"    person 4   : {test_email4}")
    print(f"    thread     : {test_thread}")
    print(f"    email_id   : {test_email_id}")
    print(f"    topic 1    : {test_topic_display}")
    print(f"    topic 2    : {test_topic2_display}")
    print(f"    keyword 1  : {test_keyword}")
    print(f"    keyword 2  : {test_keyword2}")
    print(f"    keyword 3  : {test_keyword3}")
    print()

    # ── 40 test cases (with explicit query_id for accurate metric attribution) ─
    TESTS = [

        # ── HNSW family (Q1–Q10) ─────────────────────────────────────────────
        (
            1,
            f'EXPAND "{test_email}" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH',
            "Q1  EXPAND depth-1 COMMUNICATES_WITH",
        ),
        (
            2,
            f'EXPAND "{test_email2}" DEPTH 2 EDGE_TYPE COMMUNICATES_WITH LIMIT 40',
            "Q2  EXPAND depth-2 COMMUNICATES_WITH LIMIT 40",
        ),
        (
            3,
            f'EXPAND "{test_email3}" DEPTH 2 EDGE_TYPE FORWARDED_TO',
            "Q3  EXPAND depth-2 FORWARDED_TO",
        ),
        (
            4,
            f'EXPAND "{test_email4}" DEPTH 1 EDGE_TYPE WORKS_WITH',
            "Q4  EXPAND depth-1 WORKS_WITH",
        ),
        (
            5,
            f'EXPAND "{test_email_id}" EDGE_TYPE REPLIED_TO DEPTH 3',
            "Q5  EXPAND email REPLIED_TO depth-3",
        ),
        (
            6,
            f'FREQUENT_COLLABORATORS "{test_email}" MIN_WEIGHT 5',
            "Q6  FREQUENT_COLLABORATORS min_weight=5",
        ),
        (
            7,
            f'EXPAND "{test_email}" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH TARGET "{test_email2}"',
            "Q7  EXPAND with TARGET filter",
        ),
        (
            8,
            f'EXTERNAL_CONTACTS "{test_email}"',
            "Q8  EXTERNAL_CONTACTS",
        ),
        (
            9,
            f'MUTUAL_CONTACTS "{test_email}" "{test_email2}"',
            "Q9  MUTUAL_CONTACTS",
        ),
        (
            10,
            f'EXPAND "{test_email}" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH BEFORE "2001-08-14"',
            "Q10a EXPAND BEFORE date (pre-Skilling resignation)",
        ),

        # ── ScaNN family (Q11–Q18) ────────────────────────────────────────────
        (
            11,
            f'PATH FROM "{test_email}" TO "{test_email2}"',
            "Q11 PATH same-cluster shortest path",
        ),
        (
            12,
            f'PATH FROM "{test_email4}" TO "{test_email}"',
            "Q12 PATH bridge routing",
        ),
        (
            13,
            f'PATH FROM "{test_email}" TO "external@sec.gov"',
            "Q13 PATH cross-domain (to sec.gov)",
        ),
        (
            14,
            f'ALL_PATHS "{test_email}" "{test_email3}" MAX_DEPTH 4',
            "Q14 ALL_PATHS max_depth=4",
        ),
        (
            15,
            f'FIND Email BETWEEN "{test_email}" AND "{test_email2}" TOPIC "{test_topic_display}"',
            "Q15 FIND Email BETWEEN with TOPIC filter",
        ),
        (
            16,
            f'FIND Email BETWEEN "{test_email}" AND "{test_email3}"',
            "Q16 FIND Email BETWEEN all topics",
        ),
        (
            17,
            f'FIND Person WHERE interest = "{test_topic_display}" AND domain = "enron.com"',
            "Q17 FIND Person interest + domain",
        ),
        (
            18,
            f'FIND Person WHERE interest = "{test_topic_display}" AND interest = "{test_topic2_display}"',
            "Q18 FIND Person two interests (bridge nodes)",
        ),

        # ── LSH family (Q19–Q24) ──────────────────────────────────────────────
        (
            19,
            f'FIND Email WHERE keyword = "{test_keyword}" LIMIT 50',
            "Q19 FIND Email by keyword",
        ),
        (
            20,
            f'FIND Email WHERE keyword IN ["{test_keyword}", "{test_keyword2}", "{test_keyword3}"] LIMIT 20',
            "Q20 FIND Email multi-keyword IN",
        ),
        (
            21,
            f'FIND Email WHERE topic = "{test_topic_display}" AFTER "2001-06-01" LIMIT 50',
            "Q21 FIND Email topic + AFTER date",
        ),
        (
            22,
            f'WHO_DISCUSSES "{test_topic_display}"',
            "Q22 WHO_DISCUSSES topic",
        ),
        (
            23,
            f'FIND Email WHERE topic = "{test_topic2_display}" RECIPIENT_TYPE external LIMIT 30',
            "Q23 FIND Email topic + RECIPIENT_TYPE external",
        ),
        (
            24,
            'FIND Thread WHERE topic_drift = true LIMIT 20',
            "Q24 FIND Thread WHERE topic_drift = true",
        ),

        # ── Annoy family (Q25–Q30) ────────────────────────────────────────────
        (
            25,
            'TOP_COMMUNICATORS LIMIT 10',
            "Q25 TOP_COMMUNICATORS (sent-count rank)",
        ),
        (
            26,
            'MOST_CONNECTED LIMIT 10',
            "Q26 MOST_CONNECTED (degree rank)",
        ),
        (
            27,
            f'SIMILAR_TO "{test_email}" LIMIT 10',
            "Q27 SIMILAR_TO (vector similarity)",
        ),
        (
            28,
            f'TOP_SPECIALISTS "{test_topic_display}" LIMIT 10',
            "Q28 TOP_SPECIALISTS topic",
        ),
        (
            29,
            'TOP_GENERALISTS LIMIT 10',
            "Q29 TOP_GENERALISTS (topic diversity)",
        ),
        (
            30,
            f'SIMILAR_TO "{test_email3}" LIMIT 10 NO_DIRECT_EDGE',
            "Q30 SIMILAR_TO NO_DIRECT_EDGE",
        ),

        # ── Index-only family (Q31–Q40) ───────────────────────────────────────
        (
            31,
            f'FIND Person WHERE email = "{test_email}"',
            "Q31 FIND Person by email",
        ),
        (
            32,
            f'FIND Email WHERE id = "{test_email_id}"',
            "Q32 FIND Email by id",
        ),
        (
            33,
            f'FIND Topic WHERE label = "{test_topic_display}"',
            "Q33 FIND Topic by label",
        ),
        (
            34,
            'TOP_TOPICS LIMIT 10',
            "Q34 TOP_TOPICS",
        ),
        (
            35,
            'TOP_KEYWORDS LIMIT 20',
            "Q35 TOP_KEYWORDS",
        ),
        (
            36,
            f'THREAD "{test_thread}"',
            "Q36 THREAD (all emails in order)",
        ),
        (
            37,
            'LONGEST_THREADS LIMIT 10',
            "Q37 LONGEST_THREADS",
        ),
        (
            38,
            f'THREAD_PARTICIPANTS "{test_thread}"',
            "Q38 THREAD_PARTICIPANTS",
        ),
        (
            39,
            'FIND Thread WHERE size > 10',
            "Q39 FIND Thread WHERE size > 10",
        ),
        (
            40,
            f'CONVERSATION_TREE "{test_email_id}"',
            "Q40 CONVERSATION_TREE",
        ),
    ]

    # ── Run all tests ─────────────────────────────────────────────────────────
    passed = failed = 0

    for query_id, query_str, label in TESTS:
        # Pass explicit query_id so smoke-test metrics go to the right slot.
        result = run_query(query_str, explicit_query_id=query_id)
        ok     = result["error"] is None
        status = "✓" if ok else "✗"

        if ok:
            passed += 1
            nodes  = len(result["nodes"])
            edges  = len(result["edges"])
            ms     = result["meta"].get("time_ms", "?")
            family = result["meta"].get("algo_family", "")
            traces = result["meta"].get("algo_traces", [])
            algos  = " | ".join(
                f"{t['algo']}:{t.get('time_ms','?')}ms/{t.get('node_count','?')}n"
                for t in traces
            )
            print(
                f"  {status} {label:<50} "
                f"{nodes:>4}n {edges:>4}e  {ms}ms  [{family}]"
                + (f"  traces: {algos}" if algos else "")
            )
        else:
            failed += 1
            print(f"  {status} {label:<50} ERROR: {result['error']}")

    print()
    print(f"  Results: {passed} passed / {failed} failed / {len(TESTS)} total")
    print("═" * 74)

    # ── Parser unit tests (no engine) ─────────────────────────────────────────
    print("\n  Parser unit tests (no engine):")
    from query_parser import QueryParser
    parser = QueryParser()

    parser_tests = [
        # HNSW
        (
            'EXPAND "a@b.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH',
            "EXPAND",
            {"seed": "a@b.com", "depth": 1, "edge_types": ["COMMUNICATES_WITH"]},
        ),
        (
            'EXPAND "a@b.com" DEPTH 2 EDGE_TYPE COMMUNICATES_WITH LIMIT 40',
            "EXPAND",
            {"seed": "a@b.com", "depth": 2, "limit": 40},
        ),
        (
            'EXPAND "a@b.com" DEPTH 2 EDGE_TYPE FORWARDED_TO',
            "EXPAND",
            {"seed": "a@b.com", "edge_types": ["FORWARDED_TO"]},
        ),
        (
            'EXPAND "a@b.com" DEPTH 1 EDGE_TYPE WORKS_WITH',
            "EXPAND",
            {"seed": "a@b.com", "edge_types": ["WORKS_WITH"]},
        ),
        (
            'EXPAND "email_abc123" EDGE_TYPE REPLIED_TO DEPTH 3',
            "EXPAND",
            {"seed": "email_abc123", "depth": 3, "edge_types": ["REPLIED_TO"]},
        ),
        (
            'FREQUENT_COLLABORATORS "a@b.com" MIN_WEIGHT 5',
            "FREQUENT_COLLABORATORS",
            {"email": "a@b.com", "min_weight": 5},
        ),
        (
            'EXPAND "a@b.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH TARGET "c@d.com"',
            "EXPAND",
            {"seed": "a@b.com", "target": "c@d.com"},
        ),
        (
            'EXTERNAL_CONTACTS "a@b.com"',
            "EXTERNAL_CONTACTS",
            {"email": "a@b.com"},
        ),
        (
            'MUTUAL_CONTACTS "a@b.com" "c@d.com"',
            "MUTUAL_CONTACTS",
            {"email1": "a@b.com", "email2": "c@d.com"},
        ),
        (
            'EXPAND "a@b.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH BEFORE "2001-08-14"',
            "EXPAND",
            {"seed": "a@b.com", "before": "2001-08-14"},
        ),
        # ScaNN
        (
            'PATH FROM "a@b.com" TO "c@d.com"',
            "PATH",
            {"from": "a@b.com", "to": "c@d.com"},
        ),
        (
            'ALL_PATHS "a@b.com" "c@d.com" MAX_DEPTH 4',
            "ALL_PATHS",
            {"from": "a@b.com", "to": "c@d.com", "max_depth": 4},
        ),
        (
            'FIND Email BETWEEN "a@b.com" AND "c@d.com" TOPIC "California Energy Crisis"',
            "FIND_EMAIL_BETWEEN_TOPIC",
            {"email1": "a@b.com", "email2": "c@d.com", "topic": "California Energy Crisis"},
        ),
        (
            'FIND Email BETWEEN "a@b.com" AND "c@d.com"',
            "FIND_EMAIL_BETWEEN",
            {"email1": "a@b.com", "email2": "c@d.com"},
        ),
        (
            'FIND Person WHERE interest = "California Energy Crisis" AND domain = "enron.com"',
            "FIND_PERSON_INTEREST_DOMAIN",
            {"topic": "California Energy Crisis", "domain": "enron.com"},
        ),
        (
            'FIND Person WHERE interest = "bankruptcy" AND interest = "California Energy Crisis"',
            "FIND_PERSON_TWO_INTERESTS",
            {"topic1": "bankruptcy", "topic2": "California Energy Crisis"},
        ),
        # LSH
        (
            'FIND Email WHERE keyword = "bankruptcy" LIMIT 50',
            "FIND_EMAIL_BY_KEYWORD",
            {"keyword": "bankruptcy", "limit": 50},
        ),
        (
            'FIND Email WHERE keyword IN ["shredding", "documents", "auditors"] LIMIT 20',
            "FIND_EMAIL_BY_KEYWORDS",
            {"keywords": ["shredding", "documents", "auditors"], "limit": 20},
        ),
        (
            'FIND Email WHERE topic = "California Energy Crisis" AFTER "2001-06-01" LIMIT 50',
            "FIND_EMAIL_BY_TOPIC",
            {"topic": "California Energy Crisis", "after": "2001-06-01", "limit": 50},
        ),
        (
            'WHO_DISCUSSES "California Energy Crisis"',
            "WHO_DISCUSSES",
            {"topic": "California Energy Crisis"},
        ),
        (
            'FIND Email WHERE topic = "bankruptcy" RECIPIENT_TYPE external LIMIT 30',
            "FIND_EMAIL_BY_TOPIC",
            {"topic": "bankruptcy", "recipient_type": "external", "limit": 30},
        ),
        (
            'FIND Thread WHERE topic_drift = true LIMIT 20',
            "FIND_THREAD_TOPIC_DRIFT",
            {"limit": 20},
        ),
        # Annoy
        (
            'TOP_COMMUNICATORS LIMIT 10',
            "TOP_COMMUNICATORS",
            {"limit": 10},
        ),
        (
            'MOST_CONNECTED LIMIT 10',
            "MOST_CONNECTED",
            {"limit": 10},
        ),
        (
            'SIMILAR_TO "a@b.com" LIMIT 10',
            "SIMILAR_TO",
            {"email": "a@b.com", "limit": 10},
        ),
        (
            'TOP_SPECIALISTS "California Energy Crisis" LIMIT 10',
            "TOP_SPECIALISTS",
            {"topic": "California Energy Crisis", "limit": 10},
        ),
        (
            'TOP_GENERALISTS LIMIT 10',
            "TOP_GENERALISTS",
            {"limit": 10},
        ),
        (
            'SIMILAR_TO "a@b.com" LIMIT 10 NO_DIRECT_EDGE',
            "SIMILAR_TO",
            {"email": "a@b.com", "limit": 10, "no_direct_edge": True},
        ),
        # Index-only
        (
            'FIND Person WHERE email = "a@b.com"',
            "FIND_PERSON_BY_EMAIL",
            {"email": "a@b.com"},
        ),
        (
            'FIND Email WHERE id = "email_abc123"',
            "FIND_EMAIL_BY_ID",
            {"id": "email_abc123"},
        ),
        (
            'FIND Topic WHERE label = "California Energy Crisis"',
            "FIND_TOPIC_BY_LABEL",
            {"label": "California Energy Crisis"},
        ),
        (
            'TOP_TOPICS LIMIT 10',
            "TOP_TOPICS",
            {"limit": 10},
        ),
        (
            'TOP_KEYWORDS LIMIT 20',
            "TOP_KEYWORDS",
            {"limit": 20},
        ),
        (
            'THREAD "thread_xyz"',
            "THREAD",
            {"thread_id": "thread_xyz"},
        ),
        (
            'LONGEST_THREADS LIMIT 10',
            "LONGEST_THREADS",
            {"limit": 10},
        ),
        (
            'THREAD_PARTICIPANTS "thread_xyz"',
            "THREAD_PARTICIPANTS",
            {"thread_id": "thread_xyz"},
        ),
        (
            'FIND Thread WHERE size > 10',
            "FIND_THREAD_BY_SIZE",
            {"operator": ">", "value": 10},
        ),
        (
            'CONVERSATION_TREE "email_abc123"',
            "CONVERSATION_TREE",
            {"email_id": "email_abc123"},
        ),
    ]

    p_pass = p_fail = 0
    for raw, expected_type, expected_params in parser_tests:
        pq        = parser.parse(raw)
        type_ok   = pq.query_type == expected_type
        params_ok = all(pq.params.get(k) == v for k, v in expected_params.items())
        ok        = type_ok and params_ok
        if ok:
            p_pass += 1
            print(f"    ✓ {expected_type}")
        else:
            p_fail += 1
            print(f"    ✗ {expected_type}")
            if not type_ok:
                print(f"      type: got {pq.query_type!r}, expected {expected_type!r}")
            if not params_ok:
                for k, v in expected_params.items():
                    got = pq.params.get(k)
                    if got != v:
                        print(f"      param '{k}': got {got!r}, expected {v!r}")

    print(f"\n  Parser: {p_pass} passed / {p_fail} failed")
    print("═" * 74 + "\n")
