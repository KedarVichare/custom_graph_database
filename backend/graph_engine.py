# """
# graph_engine.py
# ===============
# Stage 2 — In-memory graph store for the Enron email graph.

# PURPOSE OF THIS FILE
# --------------------
# This file is ONLY a data layer. It does three things:
#   1. Loads all node and edge JSONL files into memory
#   2. Builds indexes so any lookup is fast
#   3. Exposes raw data access methods

# What does NOT belong here (later stages):
#   - Query string parsing        → Stage 3 (query_parser.py)
#   - Query routing/dispatch      → Stage 3 (query_parser.py)
#   - 32-query formatted outputs  → Stage 3
#   - 4 search algorithm runners  → Stage 4 (search_algorithms.py)
#   - FastAPI endpoints           → Stage 5 (api.py)
#   - GUI                         → Stage 6

# INPUT FILES (all in graph_data/)
# ---------------------------------
# Node files (from nodes.py — all produced in one run, all required):
#   nodes_person.jsonl   — one record per unique email address
#   nodes_email.jsonl    — one record per email_id
#   nodes_thread.jsonl   — one record per thread_id
#   nodes_topic.jsonl    — one record per unique topic (from llm_enrichment)
#   nodes_org.jsonl      — one record per unique domain
#   nodes_keyword.jsonl  — one record per unique keyword

# Edge files (from derive_edges.py — required):
#   edges_sent.jsonl              Person → Email
#   edges_to.jsonl                Email  → Person
#   edges_cc.jsonl                Email  → Person
#   edges_replied_to.jsonl        Email  → Email
#   edges_same_thread.jsonl       Email  → Thread
#   edges_forwarded_to.jsonl      Email  → Person
#   edges_communicates_with.jsonl Person ↔ Person  (bidirectional, weight)
#   edges_works_with.jsonl        Person ↔ Person  (strong ties, weight ≥ 10)
#   edges_same_domain.jsonl       Person → Org
#   edges_keyword_mention.jsonl   Email  → Keyword
#   edges_discusses_topic.jsonl   Email  → Topic
#   edges_person_interest_topic.jsonl  Person → Topic

# Edge files (optional — only if you have BCC data):
#   edges_bcc.jsonl               Email  → Person  (dropped in most runs)

# NODE SCHEMAS (exact fields produced by nodes.py)
# -------------------------------------------------
# Person:
#   id, type, email, name, domain, is_internal,
#   sent_count, received_count, first_seen, last_seen, top_contacts,
#   synthetic_only,          ← True if person only appears in synthetic emails
#   feature_vector,          ← 24-dim float list [sent_norm, recv_norm, degree_norm,
#                               is_internal, topic_affinity_0..19]
#   topic_affinity           ← {topic_id: float} affinity score per topic

#   + degree  ← written by Pass 4 of this engine (not in the file)

# Email:
#   id, type, subject, body_snippet, timestamp, sender, recipients, cc, bcc,
#   thread_id, thread_depth, thread_root_id, parent_id, is_reply, is_forward,
#   recipient_count, is_internal, keywords, entities, message_id,
#   in_reply_to, references,
#   topic_id, topic_label, topic_keywords, topic_enriched,    ← Phase-1 raw
#   canonical_topic_id, canonical_topic_label,                ← Phase-2 canonical
#   has_external_recipient,   ← bool: any non-enron.com recipient
#   has_internal_recipient,   ← bool: any enron.com recipient
#   external_recipient_count, ← int count of external recipients
#   internal_recipient_count  ← int count of internal recipients

# Thread:
#   id, type, subject_root, start_time, end_time, size, depth,
#   root_email_id, email_ids, participants, participant_count,
#   method, has_external, duration_days,
#   dominant_topic_id,     ← stable canonical/raw topic_id of most common topic
#   dominant_topic_label,  ← display label for dominant topic
#   dominant_topic,        ← legacy alias → same as dominant_topic_label
#   topic_enriched,        ← True when dominant_topic_id is set
#   topic_drift,           ← True when shallow (depth 0-2) and deep (depth 3+)
#                             dominant topics differ (Q24)
#   shallow_topic_id,      ← dominant topic_id for depth 0-2 emails
#   shallow_topic_label,
#   deep_topic_id,         ← dominant topic_id for depth 3+ emails
#   deep_topic_label

# Topic:
#   id, type, topic_id, topic_label, topic_phrase, topic_keywords,
#   is_canonical, cluster_id, cluster_size, avg_confidence, email_count
#   Note: id = "topic_{topic_id}"
#   Lookup: topic_index[label.lower()] → node_id  (label-based)
#           topic_id_index[topic_id]   → node_id  (id-based, NEW)

# Org:
#   id, type, domain, is_internal, person_count

# Keyword:
#   id, type, keyword, email_count

# EDGE SCHEMAS (key fields per edge type)
# ----------------------------------------
# SENT:             id, type, source(Person), target(Email),
#                   timestamp, is_thread_starter, is_reply, is_forward,
#                   recipient_count, thread_id, is_synthetic

# TO / CC:          id, type, source(Email), target(Person),
#                   timestamp, recipient_role, is_internal,
#                   interaction_count, is_frequent

# BCC:              id, type, source(Email), target(Person),
#                   timestamp, recipient_role("hidden"), is_internal,
#                   interaction_count, is_frequent, shared_thread_count
#                   [optional — only present when BCC data exists]

# REPLIED_TO:       id, type, source(Email→reply), target(Email→parent),
#                   timestamp, reply_delay_seconds, reply_delay_human,
#                   parent_depth, child_depth, subject_changed, thread_id

# SAME_THREAD:      id, type, source(Email), target(Thread),
#                   depth, is_root, timestamp

# FORWARDED_TO:     id, type, source(Email), target(Person),
#                   timestamp, original_subject, original_sender, is_internal

# COMMUNICATES_WITH: id, type, source(Person), target(Person),
#                    weight, a_to_b, b_to_a, first_contact, last_contact,
#                    active_months, peak_month, shared_thread_count,
#                    topic_overlap        ← sorted list of shared topic_ids (NEW)

# WORKS_WITH:       id, type, source(Person), target(Person),
#                   weight, collaboration_score, reciprocity,
#                   reciprocity_ratio, shared_thread_count,
#                   first_contact, last_contact,
#                   topic_overlap         ← sorted list of shared topic_ids (NEW)

# SAME_DOMAIN:      id, type, source(Person), target(Org),
#                   domain, is_internal

# KEYWORD_MENTION:  id, type, source(Email), target(Keyword),
#                   keyword, timestamp

# DISCUSSES_TOPIC:  id, type, source(Email), target(Topic),
#                   topic_id, label, topic_keywords, is_primary, is_canonical,
#                   timestamp, is_internal

# PERSON_INTEREST_TOPIC: id, type, source(Person), target(Topic),
#                         topic_id, label, keywords, is_canonical,
#                         weight, as_sender, as_recipient,
#                         peak_month, topic_rank

# INDEXES BUILT
# -------------
# Hash indexes (O(1) exact lookup):
#   self.nodes{}              node_id → node dict
#   self.edges{}              edge_id → edge dict
#   self.type_index{}         node_type → set of node_ids
#   self.edge_type_index{}    edge_type → set of edge_ids
#   self.email_to_person{}    "alice@enron.com" → "p_alice@enron.com"
#   self.thread_index{}       thread_id → [email_node_ids]
#   self.domain_index{}       "enron.com" → [person_node_ids]
#   self.topic_index{}        "energy trading" → topic_node_id  (label-keyed)
#   self.topic_id_index{}     "canon_00042_energy" → topic_node_id  (id-keyed, NEW)
#   self.keyword_index{}      "california" → "kw_california"
#   self.sender_index{}       person_node_id → [email_node_ids they sent]
#   self.comm_pair_index{}    (pid_a, pid_b) → edge_id  (NEW, canonical pair key)
#   self.works_pair_index{}   (pid_a, pid_b) → edge_id  (NEW)
#   self.parent_to_children{} parent_email_id → [child_email_ids]  (NEW)
#   self._threads_with_drift  set of thread_ids where topic_drift=True  (NEW)
#   self.person_interest_index{} person_id → [edge_dict, ...]  (Issue 2)
#   self.topic_interest_index{}  topic_node_id → [edge_dict, ...]  (Issue 2)
#   self._external_recipient_email_ids  set of email_ids with external recips  (Issue 4)
#   self._internal_recipient_email_ids  set of email_ids with internal recips  (Issue 4)

# Adjacency lists (O(degree) traversal):
#   self.adj{}                node_id → [(edge_id, neighbor_id, edge_type)]
#   self.rev_adj{}            node_id → [(edge_id, neighbor_id, edge_type)]

# Sorted lists (O(1) ranking, O(log n) date range):
#   self._persons_by_sent[]      person_ids sorted by sent_count DESC  (real only, Issue 1)
#   self._persons_by_received[]  person_ids sorted by received_count DESC  (real only, Issue 1)
#   self._persons_by_degree[]    person_ids sorted by comm-degree DESC  (real only, Issue 1)
#   self._threads_by_size[]      thread_ids sorted by size DESC
#   self._email_timestamps[]     ISO timestamp strings, sorted ASC (parallel)
#   self._email_ids_sorted[]     email_ids matching above timestamps (parallel)
# """

# import json
# import os
# import time
# import bisect
# from collections import defaultdict


# # ── Configuration ──────────────────────────────────────────────────────────────
# # graph_data/ must be in the same directory as this script.
# GRAPH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_data")


# # ══════════════════════════════════════════════════════════════════════════════
# # Internal helpers
# # ══════════════════════════════════════════════════════════════════════════════

# def _read_jsonl(path: str):
#     """
#     Yield one parsed dict per line from a JSONL file.
#     Silently skips the file if missing; skips malformed lines.
#     """
#     if not os.path.exists(path):
#         return
#     with open(path, "r", encoding="utf-8") as fh:
#         for raw in fh:
#             raw = raw.strip()
#             if raw:
#                 try:
#                     yield json.loads(raw)
#                 except json.JSONDecodeError:
#                     continue


# def _p(filename: str) -> str:
#     """Return full path for a filename inside GRAPH_DIR."""
#     return os.path.join(GRAPH_DIR, filename)


# def _infer_type_from_id(node_id: str) -> str:
#     """
#     Guess node type from the ID prefix convention used in Stage 1.
#       p_       → Person
#       org_     → Org
#       kw_      → Keyword
#       topic_   → Topic
#       thread_  → Thread
#       email_   → Email
#     """
#     if node_id.startswith("p_"):       return "Person"
#     if node_id.startswith("org_"):     return "Org"
#     if node_id.startswith("kw_"):      return "Keyword"
#     if node_id.startswith("topic_"):   return "Topic"
#     if node_id.startswith("thread_"):  return "Thread"
#     if node_id.startswith("email_"):   return "Email"
#     return "Unknown"


# # ══════════════════════════════════════════════════════════════════════════════
# # GraphEngine
# # ══════════════════════════════════════════════════════════════════════════════

# class GraphEngine:
#     """
#     In-memory property graph for the Enron email corpus.

#     Call get_engine() to get the singleton instance.
#     The constructor runs all four loading passes automatically.
#     After __init__ returns the engine is fully ready — all indexes built.
#     """

#     def __init__(self):

#         # ── HASH INDEXES: core stores ─────────────────────────────────────────
#         # Every node and every edge from every JSONL file lands here.
#         # Key = string ID from the file. Value = full dict as-is.
#         # Lookup by ID: O(1).
#         self.nodes: dict[str, dict] = {}
#         self.edges: dict[str, dict] = {}

#         # ── HASH INDEXES: type grouping ───────────────────────────────────────
#         # type_index["Person"]     → set of all Person node IDs
#         # type_index["Email"]      → set of all Email node IDs   etc.
#         # edge_type_index["SENT"]  → set of all SENT edge IDs    etc.
#         # Built during loading. Used by Stage 3 to scope queries by type.
#         self.type_index:      dict[str, set] = defaultdict(set)
#         self.edge_type_index: dict[str, set] = defaultdict(set)

#         # ── ADJACENCY LISTS: graph traversal ──────────────────────────────────
#         # adj[node_id]     = [(edge_id, neighbor_id, edge_type), ...]
#         # rev_adj[node_id] = [(edge_id, neighbor_id, edge_type), ...]
#         #
#         # adj      answers: "what edges leave this node?"   (forward)
#         # rev_adj  answers: "what edges arrive at this node?" (reverse)
#         #
#         # Without rev_adj: "who emailed Bob?" requires scanning ALL edges.
#         # With rev_adj: cost = O(degree of Bob). Same principle as Neo4j's
#         # doubly-linked edge chain.
#         #
#         # edge_type stored in each tuple so traversal can filter by type
#         # without a separate self.edges lookup per entry.
#         self.adj:     dict[str, list] = defaultdict(list)
#         self.rev_adj: dict[str, list] = defaultdict(list)

#         # ── HASH INDEXES: property lookups ────────────────────────────────────
#         # Built in Pass 3. Each answers one specific lookup in O(1).

#         # "ken.lay@enron.com"  → "p_ken.lay@enron.com"
#         self.email_to_person: dict[str, str] = {}

#         # "thread_abc123"  → ["email_001", "email_002", ...]
#         self.thread_index: dict[str, list] = defaultdict(list)

#         # "enron.com"  → ["p_alice@enron.com", "p_bob@enron.com", ...]
#         self.domain_index: dict[str, list] = defaultdict(list)

#         # "energy trading" (lowercased)  → "topic_energy_trading_..."
#         # Entry point for inverted index:
#         #   topic_index[label] → topic node_id
#         #   rev_adj[topic_id] filtered for DISCUSSES_TOPIC = posting list
#         self.topic_index: dict[str, str] = {}

#         # topic_id (canonical or raw) → topic node_id  (NEW)
#         # Stable ID-based lookup. Needed because new edges carry topic_id
#         # as the join key, not label. O(1).
#         self.topic_id_index: dict[str, str] = {}

#         # "california" (lowercased)  → "kw_california"
#         # Same inverted index pattern:
#         #   keyword_index["california"] → "kw_california"
#         #   rev_adj["kw_california"] filtered for KEYWORD_MENTION = posting list
#         self.keyword_index: dict[str, str] = {}

#         # ── HASH INDEX: sender lookup ─────────────────────────────────────────
#         # "p_ken.lay@enron.com"  → ["email_001", "email_007", ...]
#         # Built INLINE during Pass 2 while reading edges_sent.jsonl.
#         # Avoids walking adj[person] and filtering for SENT edges every time.
#         self.sender_index: dict[str, list] = defaultdict(list)

#         # ── HASH INDEXES: pair lookups (NEW) ──────────────────────────────────
#         # canonical pair key = (min_pid, max_pid) — direction-independent
#         # comm_pair_index[(a,b)]  → edge_id for COMMUNICATES_WITH
#         # works_pair_index[(a,b)] → edge_id for WORKS_WITH
#         # Built INLINE during Pass 2.
#         self.comm_pair_index:  dict[tuple, str] = {}
#         self.works_pair_index: dict[tuple, str] = {}

#         # ── HASH INDEX: thread reply-tree (NEW) ───────────────────────────────
#         # parent_email_id → [child_email_ids]
#         # Built INLINE during Pass 2 from REPLIED_TO edges.
#         self.parent_to_children: dict[str, list] = defaultdict(list)

#         # ── SET: topic-drift threads (NEW) ────────────────────────────────────
#         # Set of thread_ids where topic_drift=True. Built in Pass 3.
#         self._threads_with_drift: set = set()

#         # ── DEDICATED INDEXES: PERSON_INTEREST_TOPIC (Issue 2) ───────────────
#         # Built INLINE during Pass 2 while reading edges_person_interest_topic.
#         # Avoids filtering rev_adj for this central edge family.
#         # person_interest_index[person_id] → [edge_dict, ...]
#         # topic_interest_index[topic_node_id] → [edge_dict, ...]
#         self.person_interest_index: dict[str, list] = defaultdict(list)
#         self.topic_interest_index:  dict[str, list] = defaultdict(list)

#         # ── SETS: pre-built email recipient filters (Issue 4) ─────────────────
#         # Built in Pass 3. O(1) membership test, avoids per-call O(|Email|) scan.
#         self._external_recipient_email_ids: set = set()
#         self._internal_recipient_email_ids: set = set()

#         # ── SORTED LISTS: ranking and date range ──────────────────────────────
#         # Built at end of Pass 3. Sorted once at load, used as O(1) slices.
#         #
#         # sent_count, received_count, size are all pre-computed by nodes.py —
#         # we sort an existing field, not recompute it.

#         # Parallel email lists — index i in both = same email, sorted ASC by ts.
#         # ISO-8601 strings sort correctly as plain strings, no datetime needed.
#         self._email_timestamps:  list[str] = []
#         self._email_ids_sorted:  list[str] = []

#         # Person IDs sorted by activity
#         self._persons_by_sent:     list[str] = []  # DESC by sent_count
#         self._persons_by_received: list[str] = []  # DESC by received_count
#         self._persons_by_degree:   list[str] = []  # DESC by comm-degree (Pass 4)

#         # Thread IDs sorted by email count
#         self._threads_by_size: list[str] = []  # DESC by size

#         # ── Run all four loading passes ───────────────────────────────────────
#         t0 = time.perf_counter()
#         self._pass1_load_nodes()
#         self._pass2_load_edges()
#         self._pass3_build_property_indexes()
#         self._pass4_build_degree_index()
#         elapsed = time.perf_counter() - t0
#         self._print_boot_summary(elapsed)


#     # ══════════════════════════════════════════════════════════════════════════
#     # PASS 1 — Load node files
#     # Populates: self.nodes, self.type_index
#     # ══════════════════════════════════════════════════════════════════════════

#     def _pass1_load_nodes(self):
#         """
#         Read every node JSONL file.
#         All six files are now REQUIRED — nodes.py produces them all in one run.
#         nodes_topic.jsonl is no longer optional since topic extraction is
#         integrated directly into nodes.py (not a separate patch step).
#         edges_bcc.jsonl is the only optional edge (dropped in most runs).
#         """
#         required_node_files = [
#             "nodes_person.jsonl",
#             "nodes_email.jsonl",
#             "nodes_thread.jsonl",
#             "nodes_topic.jsonl",    # FIX 1: moved from optional → required
#             "nodes_org.jsonl",
#             "nodes_keyword.jsonl",
#         ]
#         # Nothing optional at node level anymore
#         optional_node_files: list[str] = []

#         print("[GraphEngine] Pass 1 — loading nodes...")
#         for fname in required_node_files:
#             self._load_node_file(fname, required=True)
#         for fname in optional_node_files:
#             self._load_node_file(fname, required=False)

#     def _load_node_file(self, fname: str, required: bool):
#         path = _p(fname)
#         if not os.path.exists(path):
#             status = "[WARN] missing required" if required else "[SKIP] optional"
#             print(f"  {status}: {fname}")
#             return

#         count = 0
#         for rec in _read_jsonl(path):
#             nid = rec.get("id")
#             if not nid:
#                 continue
#             self.nodes[nid] = rec
#             self.type_index[rec.get("type", "Unknown")].add(nid)
#             count += 1

#         print(f"  {count:>9,}  <-- {fname}")


#     # ══════════════════════════════════════════════════════════════════════════
#     # PASS 2 — Load edge files
#     # Populates: self.edges, self.adj, self.rev_adj,
#     #            self.edge_type_index, self.sender_index
#     # ══════════════════════════════════════════════════════════════════════════

#     def _pass2_load_edges(self):
#         """
#         Read every edge JSONL file.
#         Topic edges are now required (produced in same run as nodes).
#         edges_bcc.jsonl is optional — dropped intentionally in most runs.
#         """
#         required_edge_files = [
#             "edges_sent.jsonl",
#             "edges_to.jsonl",
#             "edges_cc.jsonl",
#             "edges_replied_to.jsonl",
#             "edges_same_thread.jsonl",
#             "edges_forwarded_to.jsonl",
#             "edges_communicates_with.jsonl",
#             "edges_works_with.jsonl",
#             "edges_same_domain.jsonl",
#             "edges_keyword_mention.jsonl",
#             "edges_discusses_topic.jsonl",        # FIX 2: moved from optional → required
#             "edges_person_interest_topic.jsonl",  # FIX 2: moved from optional → required
#         ]
#         optional_edge_files = [
#             "edges_bcc.jsonl",   # intentionally dropped — kept optional in case present
#         ]

#         print("[GraphEngine] Pass 2 — loading edges...")
#         for fname in required_edge_files:
#             self._load_edge_file(fname, required=True)
#         for fname in optional_edge_files:
#             self._load_edge_file(fname, required=False)

#     def _load_edge_file(self, fname: str, required: bool):
#         path = _p(fname)
#         if not os.path.exists(path):
#             status = "[WARN] missing required" if required else "[SKIP] optional"
#             print(f"  {status}: {fname}")
#             return

#         count = 0
#         for rec in _read_jsonl(path):
#             eid   = rec.get("id")
#             src   = rec.get("source")
#             tgt   = rec.get("target")
#             etype = rec.get("type", "UNKNOWN")

#             if not (eid and src and tgt):
#                 continue

#             # Hash index: store the full edge dict
#             self.edges[eid] = rec
#             self.edge_type_index[etype].add(eid)

#             # Adjacency list: forward edge  src → tgt
#             # Adjacency list: reverse edge  tgt → src
#             # Tuple format: (edge_id, neighbor_id, edge_type)
#             # edge_type in tuple = traversal can filter without extra lookup
#             self.adj[src].append((eid, tgt, etype))
#             self.rev_adj[tgt].append((eid, src, etype))

#             # Sender index: built inline while reading SENT edges.
#             # person_id → [email_ids they sent]
#             if etype == "SENT":
#                 self.sender_index[src].append(tgt)

#             # Pair indexes: built inline for COMMUNICATES_WITH and WORKS_WITH.
#             # canonical key = (min_pid, max_pid) so direction is irrelevant.
#             elif etype == "COMMUNICATES_WITH":
#                 pair_key = (min(src, tgt), max(src, tgt))
#                 self.comm_pair_index[pair_key] = eid

#             elif etype == "WORKS_WITH":
#                 pair_key = (min(src, tgt), max(src, tgt))
#                 self.works_pair_index[pair_key] = eid

#             # Reply-tree index: built inline from REPLIED_TO edges.
#             # parent_to_children[parent_id] → [child_ids]
#             elif etype == "REPLIED_TO":
#                 # REPLIED_TO: source=child_email, target=parent_email
#                 self.parent_to_children[tgt].append(src)

#             # PERSON_INTEREST_TOPIC dedicated indexes (Issue 2):
#             # person_interest_index[person_id]   → [edge_dict, ...]
#             # topic_interest_index[topic_node_id] → [edge_dict, ...]
#             # Built inline to avoid per-query rev_adj filtering for this
#             # central edge family.
#             elif etype == "PERSON_INTEREST_TOPIC":
#                 self.person_interest_index[src].append(rec)
#                 self.topic_interest_index[tgt].append(rec)

#             # Stub guard: if an edge references a node not in self.nodes,
#             # create a minimal stub so adj lookups never crash.
#             # Should not happen normally but guards against data gaps.
#             for node_id in (src, tgt):
#                 if node_id not in self.nodes:
#                     stub_type = _infer_type_from_id(node_id)
#                     self.nodes[node_id] = {
#                         "id":    node_id,
#                         "type":  stub_type,
#                         "_stub": True,
#                     }
#                     self.type_index[stub_type].add(node_id)

#             count += 1

#         print(f"  {count:>9,}  <-- {fname}")


#     # ══════════════════════════════════════════════════════════════════════════
#     # PASS 3 — Build property indexes and sorted lists
#     # Populates: email_to_person, thread_index, domain_index,
#     #            topic_index, keyword_index,
#     #            _email_timestamps, _email_ids_sorted,
#     #            _persons_by_sent, _persons_by_received, _threads_by_size
#     # ══════════════════════════════════════════════════════════════════════════

#     def _pass3_build_property_indexes(self):
#         """
#         Single scan over self.nodes (fully populated from Pass 1 + stubs
#         from Pass 2). Builds all property hash indexes and sorted lists.

#         One scan is cheaper than N per-file scans because nodes from
#         different files all contribute to the same indexes.
#         """
#         print("[GraphEngine] Pass 3 — building property indexes...")

#         person_ids:       list[str]   = []
#         thread_ids:       list[str]   = []
#         email_date_pairs: list[tuple] = []   # (timestamp_str, email_id)

#         for nid, node in self.nodes.items():

#             # Skip stubs — created as guards in Pass 2, no real properties.
#             if node.get("_stub"):
#                 continue

#             ntype = node.get("type")

#             # ── Person ────────────────────────────────────────────────────────
#             if ntype == "Person":
#                 email = node.get("email", "")
#                 if email:
#                     self.email_to_person[email] = nid
#                 domain = node.get("domain", "")
#                 if domain:
#                     self.domain_index[domain].append(nid)
#                 person_ids.append(nid)

#             # ── Email ─────────────────────────────────────────────────────────
#             elif ntype == "Email":
#                 thread_id = node.get("thread_id", "")
#                 if thread_id:
#                     self.thread_index[thread_id].append(nid)
#                 ts = node.get("timestamp", "")
#                 if ts:
#                     email_date_pairs.append((ts, nid))
#                 # Recipient-type sets (Issue 4): O(1) membership later.
#                 if node.get("has_external_recipient", False):
#                     self._external_recipient_email_ids.add(nid)
#                 if node.get("has_internal_recipient", False):
#                     self._internal_recipient_email_ids.add(nid)

#             # ── Topic ─────────────────────────────────────────────────────────
#             elif ntype == "Topic":
#                 # FIX 3: field is confirmed as "topic_label" from new nodes.py
#                 # Old code had: node.get("label") or node.get("topic_label","")
#                 # New nodes.py always writes "topic_label" — use it directly.
#                 label = node.get("topic_label", "")
#                 if label:
#                     # Hash index: topic_label (lowercased) → topic node_id
#                     # Inverted index entry point:
#                     #   topic_index[label] → nid
#                     #   rev_adj[nid] filtered for DISCUSSES_TOPIC = posting list
#                     self.topic_index[label.lower()] = nid

#                 # topic_id_index: stable ID-based lookup (NEW)
#                 # canonical_topic_id or raw topic_id → node_id
#                 tid = node.get("topic_id", "")
#                 if tid:
#                     self.topic_id_index[tid] = nid

#             # ── Keyword ───────────────────────────────────────────────────────
#             elif ntype == "Keyword":
#                 kw = node.get("keyword", "")
#                 if kw:
#                     # Hash index: keyword string (lowercased) → kw node_id
#                     # Same inverted index pattern as Topic.
#                     self.keyword_index[kw.lower()] = nid

#             # ── Thread ────────────────────────────────────────────────────────
#             elif ntype == "Thread":
#                 thread_ids.append(nid)
#                 # topic_drift set: O(1) membership test later (NEW)
#                 if node.get("topic_drift"):
#                     self._threads_with_drift.add(nid)

#         # ── SORTED LIST: email timeline ───────────────────────────────────────
#         # Sort once. bisect on _email_timestamps for date-range queries.
#         # _email_timestamps[i] and _email_ids_sorted[i] = same email (parallel).
#         email_date_pairs.sort(key=lambda x: x[0])
#         self._email_timestamps = [ts  for ts, _   in email_date_pairs]
#         self._email_ids_sorted = [eid for _,  eid in email_date_pairs]

#         # ── SORTED LISTS: person ranking ──────────────────────────────────────
#         # Sort once. top_senders(N) = _persons_by_sent[:N]  →  O(1).
#         # Issue 1: pre-filter to exclude synthetic_only persons so the sorted
#         # lists are clean at build time — no per-call overhead in slice methods.
#         real_person_ids = [
#             pid for pid in person_ids
#             if not self.nodes[pid].get("synthetic_only", False)
#         ]
#         self._persons_by_sent = sorted(
#             real_person_ids,
#             key=lambda pid: self.nodes[pid].get("sent_count", 0),
#             reverse=True,
#         )
#         self._persons_by_received = sorted(
#             real_person_ids,
#             key=lambda pid: self.nodes[pid].get("received_count", 0),
#             reverse=True,
#         )

#         # ── SORTED LIST: thread ranking ───────────────────────────────────────
#         # Thread.size pre-computed by nodes.py. Sort once, slice forever.
#         self._threads_by_size = sorted(
#             thread_ids,
#             key=lambda tid: self.nodes[tid].get("size", 0),
#             reverse=True,
#         )

#         print(f"  email_to_person  : {len(self.email_to_person):,} entries")
#         print(f"  thread_index     : {len(self.thread_index):,} threads")
#         print(f"  domain_index     : {len(self.domain_index):,} domains")
#         print(f"  topic_index      : {len(self.topic_index):,} topics (label-keyed)")
#         print(f"  topic_id_index   : {len(self.topic_id_index):,} topics (id-keyed)")
#         print(f"  keyword_index    : {len(self.keyword_index):,} keywords")
#         print(f"  sender_index     : {len(self.sender_index):,} senders")
#         print(f"  comm_pair_index  : {len(self.comm_pair_index):,} pairs")
#         print(f"  works_pair_index : {len(self.works_pair_index):,} pairs")
#         print(f"  parent→children  : {len(self.parent_to_children):,} parents")
#         print(f"  drift threads    : {len(self._threads_with_drift):,}")
#         print(f"  ext recip emails : {len(self._external_recipient_email_ids):,} (Issue 4)")
#         print(f"  int recip emails : {len(self._internal_recipient_email_ids):,} (Issue 4)")
#         print(f"  emails_by_date   : {len(self._email_timestamps):,} emails indexed")
#         print(f"  persons_by_sent  : {len(self._persons_by_sent):,} persons ranked (real only)")
#         print(f"  threads_by_size  : {len(self._threads_by_size):,} threads ranked")


#     # ══════════════════════════════════════════════════════════════════════════
#     # PASS 4 — Build communication-degree sorted list
#     # Populates: self._persons_by_degree
#     #
#     # Separate from Pass 3 because it reads edge_type_index["COMMUNICATES_WITH"]
#     # which is only fully built after Pass 2 completes.
#     #
#     # Also writes a "degree" field directly onto each Person node dict so
#     # Stage 3 can read it without recomputing.
#     #
#     # _persons_by_degree is used by Stage 4 for HNSW layering and ANNOY tree.
#     # ══════════════════════════════════════════════════════════════════════════

#     def _pass4_build_degree_index(self):
#         """
#         Compute COMMUNICATES_WITH degree per Person node.
#         Degree = number of unique partners this person has a COMMUNICATES_WITH
#         edge to (counted in both directions).
#         """
#         print("[GraphEngine] Pass 4 — building degree index...")

#         comm_eids = self.edge_type_index.get("COMMUNICATES_WITH", set())
#         degree: dict[str, int] = defaultdict(int)

#         for eid in comm_eids:
#             edge = self.edges.get(eid)
#             if not edge:
#                 continue
#             degree[edge["source"]] += 1
#             degree[edge["target"]] += 1

#         # Write degree back onto each Person node so Stage 3 can read it
#         for pid, deg in degree.items():
#             if pid in self.nodes:
#                 self.nodes[pid]["degree"] = deg

#         # Sort all person IDs by degree descending.
#         # Issue 1: pre-filter to exclude synthetic_only so the sorted list is
#         # clean — consistent with _persons_by_sent / _persons_by_received.
#         person_ids = [
#             pid for pid in self.type_index.get("Person", set())
#             if not self.nodes.get(pid, {}).get("synthetic_only", False)
#         ]
#         self._persons_by_degree = sorted(
#             person_ids,
#             key=lambda pid: degree.get(pid, 0),
#             reverse=True,
#         )

#         print(f"  persons_by_degree: {len(self._persons_by_degree):,} persons ranked")
#         if self._persons_by_degree:
#             top_pid  = self._persons_by_degree[0]
#             top_node = self.nodes.get(top_pid, {})
#             print(f"  highest degree   : {top_node.get('name', top_pid)} "
#                   f"({degree.get(top_pid, 0)} unique partners)")


#     # ══════════════════════════════════════════════════════════════════════════
#     # BOOT SUMMARY
#     # ══════════════════════════════════════════════════════════════════════════

#     def _print_boot_summary(self, elapsed: float):
#         print(f"\n[GraphEngine] Ready in {elapsed:.2f}s")
#         print(f"  Total nodes : {len(self.nodes):,}")
#         print(f"  Total edges : {len(self.edges):,}")
#         print()
#         print("  Node type breakdown:")
#         for ntype, ids in sorted(self.type_index.items()):
#             print(f"    {ntype:<16}: {len(ids):>9,}")
#         print()
#         print("  Edge type breakdown:")
#         for etype, ids in sorted(self.edge_type_index.items()):
#             print(f"    {etype:<30}: {len(ids):>9,}")


#     # ══════════════════════════════════════════════════════════════════════════
#     # RAW DATA ACCESS — the only public interface of Stage 2
#     #
#     # These methods are called by Stage 3 (QueryDispatcher).
#     # They return raw data — no formatting, no subgraph packaging.
#     # Each method documents: which index it hits, what it returns,
#     # which Stage 3 queries use it.
#     # ══════════════════════════════════════════════════════════════════════════

#     # ── Single node lookups (Hash index — O(1)) ───────────────────────────────

#     def get_node(self, node_id: str) -> dict | None:
#         """
#         Return the full node dict for any node_id. O(1).
#         Used by: every query that needs to hydrate a node by ID.
#         """
#         return self.nodes.get(node_id)

#     def get_edge(self, edge_id: str) -> dict | None:
#         """Return the full edge dict for any edge_id. O(1)."""
#         return self.edges.get(edge_id)

#     def get_person_by_email(self, email: str) -> dict | None:
#         """
#         Return Person node dict for an email address string.
#         Index: email_to_person → nodes. Two O(1) lookups.
#         Used by: Q1, all PATH queries, FREQUENT_COLLABORATORS, etc.
#         """
#         email = email.strip().lower()
#         nid   = self.email_to_person.get(email)
#         return self.nodes.get(nid) if nid else None

#     def get_person_id_by_email(self, email: str) -> str | None:
#         """
#         Return just the node_id for an email address string. O(1).
#         Used by Stage 3 BFS/DFS when only the ID is needed.
#         """
#         return self.email_to_person.get(email.strip().lower())

#     def get_thread(self, thread_id: str) -> dict | None:
#         """
#         Return Thread node dict. O(1).
#         Used by: Q5, Q9, Q28, Q29, Q30, Q31, Q32.
#         """
#         node = self.nodes.get(thread_id)
#         return node if node and node.get("type") == "Thread" else None

#     def get_email(self, email_id: str) -> dict | None:
#         """Return Email node dict. O(1)."""
#         node = self.nodes.get(email_id)
#         return node if node and node.get("type") == "Email" else None

#     def get_topic(self, label: str) -> dict | None:
#         """
#         Return Topic node dict by label string. Two O(1) lookups.
#         Index: topic_index (keyed by topic_label lowercased) → nodes.
#         Used by: Q4, Q14, Q15, Q18, WHO_DISCUSSES.
#         Returns None only if label not found (all topics load at startup now).
#         """
#         nid = self.topic_index.get(label.strip().lower())
#         return self.nodes.get(nid) if nid else None

#     def get_keyword(self, keyword: str) -> dict | None:
#         """
#         Return Keyword node dict. Two O(1) lookups.
#         Index: keyword_index → nodes.
#         Used by: Q16, Q17.
#         """
#         nid = self.keyword_index.get(keyword.strip().lower())
#         return self.nodes.get(nid) if nid else None

#     def get_org(self, domain: str) -> dict | None:
#         """
#         Return Org node dict for a domain string. O(1).
#         Used by: Q25 (external persons grouped by org).
#         """
#         return self.nodes.get(f"org_{domain.lower()}")

#     def get_all_topics(self) -> list[dict]:
#         """
#         Return all Topic node dicts.
#         Used by: Q19 (TOP_TOPICS), Q20 iteration.
#         """
#         return [
#             self.nodes[nid]
#             for nid in self.type_index.get("Topic", set())
#             if not self.nodes[nid].get("_stub")
#         ]

#     def get_all_keywords(self) -> list[dict]:
#         """
#         Return all Keyword node dicts.
#         Used by: Q20 (TOP_KEYWORDS).
#         """
#         return [
#             self.nodes[nid]
#             for nid in self.type_index.get("Keyword", set())
#             if not self.nodes[nid].get("_stub")
#         ]

#     # ── Multi-node lookups (Hash index + type_index) ──────────────────────────

#     def get_nodes_by_type(self, node_type: str) -> set:
#         """
#         Return set of all node IDs of a given type. O(1).
#         Prefer the sorted lists for large types (Person, Email, Thread).
#         Used by: Stage 3 for type-scoped scans.
#         """
#         return self.type_index.get(node_type, set())

#     def get_edges_by_type(self, edge_type: str) -> set:
#         """Return set of all edge IDs of a given type. O(1)."""
#         return self.edge_type_index.get(edge_type, set())

#     def get_emails_in_thread(self, thread_id: str) -> list[dict]:
#         """
#         Return all Email nodes in a thread, sorted by timestamp.
#         Index: thread_index → nodes. O(1) + O(k log k).
#         Used by: Q9, Q28, Q29, Q30.
#         """
#         email_ids = self.thread_index.get(thread_id, [])
#         emails    = [self.nodes[eid] for eid in email_ids if eid in self.nodes]
#         emails.sort(key=lambda e: e.get("timestamp") or "")
#         return emails

#     def get_sent_emails(self, person_node_id: str) -> list[str]:
#         """
#         Return list of email_ids that a Person sent. O(1).
#         Index: sender_index.
#         Returns IDs only — caller hydrates if needed.
#         Used by: filter_emails(sender=...), threads_involving, Q17 date range.
#         """
#         return self.sender_index.get(person_node_id, [])

#     def get_persons_in_domain(self, domain: str) -> list[dict]:
#         """
#         Return all Person nodes with a given domain. O(1) + O(k).
#         Index: domain_index.
#         Used by: Q24 (internal), Q25 (external), Stage 4 ScaNN clustering.
#         """
#         pids = self.domain_index.get(domain.lower(), [])
#         return [self.nodes[pid] for pid in pids if pid in self.nodes]

#     # ── Adjacency access (Adjacency list — O(degree)) ─────────────────────────

#     def get_neighbors(
#         self,
#         node_id:    str,
#         edge_types: list[str] | None = None,
#         direction:  str              = "out",
#     ) -> list[tuple]:
#         """
#         Return adjacency list entries for a node.
#         Each entry is a tuple: (edge_id, neighbor_node_id, edge_type)

#         direction="out"  → self.adj[node_id]     (edges leaving)
#         direction="in"   → self.rev_adj[node_id] (edges arriving)
#         direction="both" → both

#         edge_types: if given, only return entries where type is in the list.
#         Cost: O(degree). Does NOT scan all edges.
#         Used by: Stage 3 expand(), BFS/DFS traversal.
#         Returns raw tuples — Stage 3 hydrates as needed.
#         """
#         et_set  = set(edge_types) if edge_types else None
#         results = []

#         if direction in ("out", "both"):
#             for entry in self.adj.get(node_id, []):
#                 if et_set is None or entry[2] in et_set:
#                     results.append(entry)

#         if direction in ("in", "both"):
#             for entry in self.rev_adj.get(node_id, []):
#                 if et_set is None or entry[2] in et_set:
#                     results.append(entry)

#         return results

#     def get_forward_adj(self, node_id: str) -> list[tuple]:
#         """
#         Raw forward adjacency list: [(edge_id, neighbor_id, edge_type), ...]
#         O(1) dict lookup. Used by Stage 3 BFS inner loop.
#         """
#         return self.adj.get(node_id, [])

#     def get_reverse_adj(self, node_id: str) -> list[tuple]:
#         """
#         Raw reverse adjacency list. O(1) dict lookup.
#         Used to answer "who emailed X?", "which emails discuss topic Y?" etc.
#         """
#         return self.rev_adj.get(node_id, [])

#     # ── Inverted index access (topic / keyword posting lists) ─────────────────

#     def get_emails_by_topic(self, topic_label: str) -> list[str]:
#         """
#         Return list of email_ids that discuss a topic. O(1) + O(k).
#         Index: topic_index → rev_adj filtered for DISCUSSES_TOPIC.
#         The rev_adj list for a topic node IS the posting list.
#         Used by: Q14, Q15, Q18.
#         Returns IDs only.
#         """
#         topic_node = self.get_topic(topic_label)
#         if not topic_node:
#             return []
#         return [
#             src for (_, src, et) in self.rev_adj.get(topic_node["id"], [])
#             if et == "DISCUSSES_TOPIC"
#         ]

#     def get_persons_by_topic(self, topic_label: str) -> list[tuple]:
#         """
#         Return list of (person_node_id, edge_dict) for persons interested
#         in a topic via PERSON_INTEREST_TOPIC edges. O(1) + O(k).
#         Used by: Q15, Q18 (WHO_DISCUSSES).
#         Returns (node_id, edge) tuples — caller hydrates person nodes.
#         Uses topic_interest_index (Issue 2) instead of rev_adj.
#         """
#         topic_node = self.get_topic(topic_label)
#         if not topic_node:
#             return []
#         return [
#             (edge.get("source"), edge)
#             for edge in self.topic_interest_index.get(topic_node["id"], [])
#         ]

#     def get_emails_by_keyword(self, keyword: str) -> list[str]:
#         """
#         Return list of email_ids that mention a keyword. O(1) + O(k).
#         Index: keyword_index → rev_adj filtered for KEYWORD_MENTION.
#         Used by: Q16, Q17.
#         Returns IDs only.
#         """
#         kw_node = self.get_keyword(keyword)
#         if not kw_node:
#             return []
#         return [
#             src for (_, src, et) in self.rev_adj.get(kw_node["id"], [])
#             if et == "KEYWORD_MENTION"
#         ]

#     # ── Topic: ID-based accessors (NEW) ──────────────────────────────────────

#     def get_topic_by_id(self, topic_id: str) -> dict | None:
#         """
#         Return Topic node dict by its topic_id (canonical or raw). O(1).
#         Index: topic_id_index.
#         Preferred over get_topic(label) when a topic_id is already known,
#         because IDs are stable across pipeline runs; labels may change.
#         Used by: all canonical-topic-aware queries.
#         """
#         nid = self.topic_id_index.get(topic_id)
#         return self.nodes.get(nid) if nid else None

#     def get_emails_by_topic_id(self, topic_id: str) -> list[str]:
#         """
#         Return list of email_ids that discuss a topic identified by topic_id.
#         O(1) + O(k). Index: topic_id_index → rev_adj[topic_node_id].
#         Stable alternative to get_emails_by_topic(label).
#         Used by: canonical-topic email filters, Q14/Q15/Q18 variants.
#         Returns IDs only.
#         """
#         topic_node = self.get_topic_by_id(topic_id)
#         if not topic_node:
#             return []
#         return [
#             src for (_, src, et) in self.rev_adj.get(topic_node["id"], [])
#             if et == "DISCUSSES_TOPIC"
#         ]

#     def get_persons_by_topic_id(self, topic_id: str) -> list[tuple]:
#         """
#         Return list of (person_node_id, edge_dict) for persons with a
#         PERSON_INTEREST_TOPIC edge to this topic_id. O(1) + O(k).
#         Index: topic_id_index → topic_interest_index (Issue 2).
#         Stable alternative to get_persons_by_topic(label).
#         Used by: WHO_DISCUSSES, Q22, Q28.
#         Returns (node_id, edge) tuples.
#         """
#         topic_node = self.get_topic_by_id(topic_id)
#         if not topic_node:
#             return []
#         return [
#             (edge.get("source"), edge)
#             for edge in self.topic_interest_index.get(topic_node["id"], [])
#         ]

#     def get_topics_for_person(self, person_node_id: str) -> list[tuple]:
#         """
#         Return list of (topic_node_id, edge_dict) for all topics a person
#         is interested in via PERSON_INTEREST_TOPIC edges. O(1) + O(k).
#         Index: person_interest_index (Issue 2).
#         Used by: topic-affinity queries, feature-vector hydration.
#         Returns (topic_node_id, edge) tuples — caller hydrates topic nodes.
#         """
#         return [
#             (edge.get("target"), edge)
#             for edge in self.person_interest_index.get(person_node_id, [])
#         ]

#     # ── Person: feature vector and synthetic filter (NEW) ────────────────────

#     def get_person_feature_vector(self, person_node_id: str) -> list[float] | None:
#         """
#         Return the 24-dim feature vector for a Person node, or None.
#         Vector layout: [sent_norm, recv_norm, degree_norm, is_internal,
#                         topic_affinity_0 .. topic_affinity_19]
#         Source of truth for Stage 4 Annoy/VP-Tree index building.
#         Used by: Q25-Q30 (similarity search).
#         """
#         node = self.nodes.get(person_node_id)
#         if not node or node.get("type") != "Person":
#             return None
#         return node.get("feature_vector")

#     def get_all_real_person_ids(self) -> list[str]:
#         """
#         Return person_ids where synthetic_only=False (i.e. appeared in at
#         least one real, non-synthetic email). O(|Person|) first call.
#         Excludes synthetic-only stubs so ranking queries aren't polluted.
#         Used by: degree ranking, TOP_COMMUNICATORS, Annoy index building.
#         """
#         return [
#             pid for pid in self.type_index.get("Person", set())
#             if pid in self.nodes
#             and not self.nodes[pid].get("_stub")
#             and not self.nodes[pid].get("synthetic_only", False)
#         ]

#     # ── Email: recipient-type filters (NEW) ──────────────────────────────────

#     def get_emails_with_external_recipients(self) -> list[str]:
#         """
#         Return email_ids where has_external_recipient=True. O(1).
#         Index: _external_recipient_email_ids (built in Pass 3, Issue 4).
#         Avoids O(|Email|) node scan on every call.
#         Used by: RECIPIENT_TYPE external filters, Q-pattern external queries.
#         Returns IDs only.
#         """
#         return list(self._external_recipient_email_ids)

#     def get_emails_with_internal_recipients(self) -> list[str]:
#         """
#         Return email_ids where has_internal_recipient=True. O(1).
#         Index: _internal_recipient_email_ids (built in Pass 3, Issue 4).
#         Returns IDs only.
#         """
#         return list(self._internal_recipient_email_ids)

#     # ── Thread: topic-drift accessor (NEW) ───────────────────────────────────

#     def get_threads_with_topic_drift(self) -> list[dict]:
#         """
#         Return all Thread nodes where topic_drift=True. O(1) set lookup.
#         Index: _threads_with_drift (built in Pass 3 from Thread.topic_drift).
#         Used by: Q24 (LSH topic-drift query).
#         """
#         return [
#             self.nodes[tid]
#             for tid in self._threads_with_drift
#             if tid in self.nodes
#         ]

#     # ── Communication pair lookups (NEW) ─────────────────────────────────────

#     def get_comm_edge(self, pid_a: str, pid_b: str) -> dict | None:
#         """
#         Return the COMMUNICATES_WITH edge between two persons, or None.
#         O(1). Index: comm_pair_index keyed by (min_pid, max_pid).
#         Used by: pair-metadata lookups, no-direct-edge checks.
#         """
#         key = (min(pid_a, pid_b), max(pid_a, pid_b))
#         eid = self.comm_pair_index.get(key)
#         return self.edges.get(eid) if eid else None

#     def get_works_edge(self, pid_a: str, pid_b: str) -> dict | None:
#         """
#         Return the WORKS_WITH edge between two persons, or None. O(1).
#         Index: works_pair_index.
#         """
#         key = (min(pid_a, pid_b), max(pid_a, pid_b))
#         eid = self.works_pair_index.get(key)
#         return self.edges.get(eid) if eid else None

#     # ── Thread reply-tree (NEW) ───────────────────────────────────────────────

#     def get_children_of(self, email_id: str) -> list[str]:
#         """
#         Return direct child email_ids that replied to this email. O(1).
#         Index: parent_to_children (built from REPLIED_TO edges in Pass 2).
#         Used by: thread-tree traversal, reply-chain queries.
#         Returns IDs only.
#         """
#         return self.parent_to_children.get(email_id, [])

#     # ── Sorted list access (O(1) ranking, O(log n) date range) ───────────────

#     def get_top_senders(self, limit: int = 20) -> list[dict]:
#         """
#         Top N persons by sent_count. O(1) slice.
#         sent_count pre-computed by nodes.py.
#         Used by: Q21 (TOP_COMMUNICATORS contribution).
#         """
#         return [
#             self.nodes[pid]
#             for pid in self._persons_by_sent[:limit]
#             if pid in self.nodes
#         ]

#     def get_top_receivers(self, limit: int = 20) -> list[dict]:
#         """Top N persons by received_count. O(1) slice."""
#         return [
#             self.nodes[pid]
#             for pid in self._persons_by_received[:limit]
#             if pid in self.nodes
#         ]

#     def get_top_connectors(self, limit: int = 20) -> list[dict]:
#         """
#         Top N persons by COMMUNICATES_WITH degree. O(1) slice.
#         Used by: Q22 (MOST_CONNECTED), Stage 4 HNSW layer building.
#         """
#         return [
#             self.nodes[pid]
#             for pid in self._persons_by_degree[:limit]
#             if pid in self.nodes
#         ]

#     def get_longest_threads(self, limit: int = 10) -> list[dict]:
#         """
#         Top N threads by email count. O(1) slice.
#         Thread.size pre-computed by nodes.py.
#         Used by: Q31 (LONGEST_THREADS).
#         """
#         return [
#             self.nodes[tid]
#             for tid in self._threads_by_size[:limit]
#             if tid in self.nodes
#         ]

#     def get_emails_in_date_range(
#         self,
#         date_from: str,
#         date_to:   str,
#     ) -> list[str]:
#         """
#         Return email_ids with timestamp in [date_from, date_to]. O(log n + k).
#         Index: binary search on _email_timestamps.

#         Both args are ISO prefix strings: "2001-01-01" or "2001-01-01T10:00"
#         The "\\xff" suffix on date_to includes all timestamps starting with
#         date_to regardless of time component.

#         Returns IDs only — caller hydrates as needed.
#         Used by: Q16 (keyword + date), Q17 (multi-keyword).
#         """
#         lo = bisect.bisect_left( self._email_timestamps, date_from)
#         hi = bisect.bisect_right(self._email_timestamps, date_to + "\xff")
#         return self._email_ids_sorted[lo:hi]

#     # ── Pre-sorted person lists (for Stage 4 algorithm indexes) ───────────────

#     def get_persons_by_degree_rank(self) -> list[str]:
#         """
#         Full list of person_ids sorted by comm-degree descending.
#         Used by Stage 4 to build HNSW layers and ANNOY feature tree.
#         """
#         return self._persons_by_degree

#     def get_all_person_ids(self) -> list[str]:
#         """
#         List of all Person node IDs (unordered).
#         Used by Stage 4 to build LSH buckets and ScaNN clusters.
#         """
#         return list(self.type_index.get("Person", set()))

#     # ── Stats / diagnostics ───────────────────────────────────────────────────

#     def stats(self) -> dict:
#         """
#         Return a summary dict of all index sizes.
#         Used by FastAPI /stats endpoint (Stage 5).
#         """
#         return {
#             "total_nodes": len(self.nodes),
#             "total_edges": len(self.edges),
#             "node_counts": {
#                 t: len(ids)
#                 for t, ids in self.type_index.items()
#             },
#             "edge_counts": {
#                 t: len(ids)
#                 for t, ids in self.edge_type_index.items()
#             },
#             "topics_loaded": len(self.topic_index) > 0,
#             "indexes": {
#                 "email_to_person":     len(self.email_to_person),
#                 "thread_index":        len(self.thread_index),
#                 "domain_index":        len(self.domain_index),
#                 "topic_index":         len(self.topic_index),
#                 "topic_id_index":      len(self.topic_id_index),
#                 "keyword_index":       len(self.keyword_index),
#                 "sender_index":        len(self.sender_index),
#                 "comm_pair_index":     len(self.comm_pair_index),
#                 "works_pair_index":    len(self.works_pair_index),
#                 "parent_to_children":  len(self.parent_to_children),
#                 "drift_threads":       len(self._threads_with_drift),
#                 "person_interest_idx": len(self.person_interest_index),
#                 "topic_interest_idx":  len(self.topic_interest_index),
#                 "ext_recip_emails":    len(self._external_recipient_email_ids),
#                 "int_recip_emails":    len(self._internal_recipient_email_ids),
#                 "emails_by_date":      len(self._email_timestamps),
#                 "persons_by_sent":     len(self._persons_by_sent),
#                 "persons_by_degree":   len(self._persons_by_degree),
#                 "threads_by_size":     len(self._threads_by_size),
#             },
#         }


# # ══════════════════════════════════════════════════════════════════════════════
# # Singleton accessor
# # ══════════════════════════════════════════════════════════════════════════════

# _engine_instance: GraphEngine | None = None


# def get_engine() -> GraphEngine:
#     """
#     Return the singleton GraphEngine, constructing it on first call.

#     Stage 3 (query_parser.py) and Stage 5 (api.py) both import this.
#     The engine is built once at server startup — every subsequent call
#     returns the already-loaded instance instantly.

#     Usage:
#         from graph_engine import get_engine
#         g = get_engine()
#         node = g.get_person_by_email("ken.lay@enron.com")
#     """
#     global _engine_instance
#     if _engine_instance is None:
#         _engine_instance = GraphEngine()
#     return _engine_instance


# # ══════════════════════════════════════════════════════════════════════════════
# # Smoke test — run directly to verify everything loaded correctly
# # python graph_engine.py
# # ══════════════════════════════════════════════════════════════════════════════

# if __name__ == "__main__":
#     g = get_engine()

#     print("\n── Smoke tests ──────────────────────────────────────────────")

#     # 1. Hash index: person by email
#     person = g.get_person_by_email("ken.lay@enron.com")
#     print(f"get_person_by_email  : {person.get('name') if person else 'NOT FOUND'}")

#     # 2. Sorted list slice: top senders O(1)
#     top5 = g.get_top_senders(limit=5)
#     print(f"get_top_senders(5)   : {[(p.get('name'), p.get('sent_count')) for p in top5]}")

#     # 3. Sorted list slice: longest threads O(1)
#     long3 = g.get_longest_threads(limit=3)
#     print(f"get_longest_threads  : {[(t.get('id'), t.get('size')) for t in long3]}")

#     # 4. Sorted list + bisect: date range O(log n + k)
#     jan_ids = g.get_emails_in_date_range("2001-01-01", "2001-01-31")
#     print(f"emails Jan 2001      : {len(jan_ids)} emails")

#     # 5. Inverted index: keyword posting list
#     cal_ids = g.get_emails_by_keyword("california")
#     print(f"keyword 'california' : {len(cal_ids)} emails")

#     # 6. Inverted index: topic posting list by label (legacy)
#     topic_ids = g.get_emails_by_topic("california energy crisis")
#     print(f"topic energy crisis  : {len(topic_ids)} emails")

#     # 7. Topic node: check email_count field is present
#     all_topics = g.get_all_topics()
#     print(f"total topics loaded  : {len(all_topics)}")
#     if all_topics:
#         sample = sorted(all_topics, key=lambda t: t.get("email_count", 0), reverse=True)[0]
#         print(f"top topic            : {sample.get('topic_label')} "
#               f"({sample.get('email_count', 0)} emails)")

#     # 8. Thread dominant_topic: check both id and label are populated
#     if long3:
#         top_thread = long3[0]
#         print(f"top thread topic_id  : {top_thread.get('dominant_topic_id', 'None')}")
#         print(f"top thread topic_lbl : {top_thread.get('dominant_topic_label', 'None')}")

#     # 9. Adjacency list: neighbors of Ken Lay
#     if person:
#         pid      = person["id"]
#         nbrs     = g.get_neighbors(pid, direction="out")
#         by_type: dict[str, int] = defaultdict(int)
#         for _, _, et in nbrs:
#             by_type[et] += 1
#         print(f"Ken Lay out-edges    : {dict(by_type)}")

#     # 10. Thread index: emails in longest thread
#     if long3:
#         emails_in = g.get_emails_in_thread(long3[0]["id"])
#         print(f"emails in top thread : {len(emails_in)}")

#     # 11. Sender index: emails sent by Ken Lay
#     if person:
#         sent = g.get_sent_emails(person["id"])
#         print(f"Ken Lay sent emails  : {len(sent)}")

#     # 12. Persons by topic (WHO_DISCUSSES pattern — label-based)
#     energy_persons = g.get_persons_by_topic("california energy crisis")
#     print(f"people on energy topic: {len(energy_persons)}")

#     # 13. NEW: topic_id_index — get topic node by stable ID
#     if all_topics:
#         sample_tid = sample.get("topic_id", "")
#         if sample_tid:
#             node_by_id = g.get_topic_by_id(sample_tid)
#             print(f"get_topic_by_id      : {node_by_id.get('topic_label') if node_by_id else 'NOT FOUND'}")

#     # 14. NEW: topic-drift threads
#     drift_threads = g.get_threads_with_topic_drift()
#     print(f"threads with drift   : {len(drift_threads)}")

#     # 15. NEW: real persons (exclude synthetic-only)
#     real_pids = g.get_all_real_person_ids()
#     all_pids  = list(g.type_index.get("Person", set()))
#     print(f"real persons         : {len(real_pids)} / {len(all_pids)} total")

#     # 16. NEW: feature vector for Ken Lay
#     if person:
#         fv = g.get_person_feature_vector(person["id"])
#         print(f"Ken Lay feature_vec  : {fv[:4] if fv else 'None'} ... (first 4 dims)")

#     # 17. NEW: comm pair edge lookup
#     if person and top5:
#         other = top5[0]
#         if other["id"] != person["id"]:
#             comm_e = g.get_comm_edge(person["id"], other["id"])
#             print(f"comm_pair (Lay↔top1) : {'found' if comm_e else 'no edge'}")

#     # 18. NEW: external-recipient emails
#     ext_emails = g.get_emails_with_external_recipients()
#     print(f"emails w/ ext recip  : {len(ext_emails)}")

#     # 19. NEW: reply-tree children
#     if jan_ids:
#         children = g.get_children_of(jan_ids[0])
#         print(f"children of jan[0]   : {len(children)} direct replies")

#     # 20. Full index inventory
#     s = g.stats()
#     print(f"\nIndex inventory:")
#     for k, v in s["indexes"].items():
#         print(f"  {k:<24}: {v:>8,}")
"""
graph_engine.py
===============
Stage 2 — In-memory graph store for the Enron email graph.

PURPOSE OF THIS FILE
--------------------
This file is ONLY a data layer. It does three things:
  1. Loads all node and edge JSONL files into memory
  2. Builds indexes so any lookup is fast
  3. Exposes raw data access methods

What does NOT belong here (later stages):
  - Query string parsing        → Stage 3 (query_parser.py)
  - Query routing/dispatch      → Stage 3 (query_parser.py)
  - 32-query formatted outputs  → Stage 3
  - 4 search algorithm runners  → Stage 4 (search_algorithms.py)
  - FastAPI endpoints           → Stage 5 (api.py)
  - GUI                         → Stage 6

INPUT FILES (all in graph_data/)
---------------------------------
Node files (from nodes.py — all produced in one run, all required):
  nodes_person.jsonl   — one record per unique email address
  nodes_email.jsonl    — one record per email_id
  nodes_thread.jsonl   — one record per thread_id
  nodes_topic.jsonl    — one record per unique topic (from llm_enrichment)
  nodes_org.jsonl      — one record per unique domain
  nodes_keyword.jsonl  — one record per unique keyword

Edge files (from derive_edges.py — required):
  edges_sent.jsonl              Person → Email
  edges_to.jsonl                Email  → Person
  edges_cc.jsonl                Email  → Person
  edges_replied_to.jsonl        Email  → Email
  edges_same_thread.jsonl       Email  → Thread
  edges_forwarded_to.jsonl      Email  → Person
  edges_communicates_with.jsonl Person ↔ Person  (bidirectional, weight)
  edges_works_with.jsonl        Person ↔ Person  (strong ties, weight ≥ 10)
  edges_same_domain.jsonl       Person → Org
  edges_keyword_mention.jsonl   Email  → Keyword
  edges_discusses_topic.jsonl   Email  → Topic
  edges_person_interest_topic.jsonl  Person → Topic

Edge files (optional — only if you have BCC data):
  edges_bcc.jsonl               Email  → Person  (dropped in most runs)

NODE SCHEMAS (exact fields produced by nodes.py)
-------------------------------------------------
Person:
  id, type, email, name, domain, is_internal,
  sent_count, received_count, first_seen, last_seen, top_contacts,
  synthetic_only,          ← True if person only appears in synthetic emails
  feature_vector,          ← 24-dim float list [sent_norm, recv_norm, degree_norm,
                              is_internal, topic_affinity_0..19]
  topic_affinity           ← {topic_id: float} affinity score per topic

  + degree  ← written by Pass 4 of this engine (not in the file)

Email:
  id, type, subject, body_snippet, timestamp, sender, recipients, cc, bcc,
  thread_id, thread_depth, thread_root_id, parent_id, is_reply, is_forward,
  recipient_count, is_internal, keywords, entities, message_id,
  in_reply_to, references,
  topic_id, topic_label, topic_keywords, topic_enriched,    ← Phase-1 raw
  canonical_topic_id, canonical_topic_label,                ← Phase-2 canonical
  has_external_recipient,   ← bool: any non-enron.com recipient
  has_internal_recipient,   ← bool: any enron.com recipient
  external_recipient_count, ← int count of external recipients
  internal_recipient_count  ← int count of internal recipients

Thread:
  id, type, subject_root, start_time, end_time, size, depth,
  root_email_id, email_ids, participants, participant_count,
  method, has_external, duration_days,
  dominant_topic_id,     ← stable canonical/raw topic_id of most common topic
  dominant_topic_label,  ← display label for dominant topic
  dominant_topic,        ← legacy alias → same as dominant_topic_label
  topic_enriched,        ← True when dominant_topic_id is set
  topic_drift,           ← True when shallow (depth 0-2) and deep (depth 3+)
                            dominant topics differ (Q24)
  shallow_topic_id,      ← dominant topic_id for depth 0-2 emails
  shallow_topic_label,
  deep_topic_id,         ← dominant topic_id for depth 3+ emails
  deep_topic_label

Topic:
  id, type, topic_id, topic_label, topic_phrase, topic_keywords,
  is_canonical, cluster_id, cluster_size, avg_confidence, email_count
  Note: id = "topic_{topic_id}"
  Lookup: topic_index[label.lower()] → node_id  (label-based)
          topic_id_index[topic_id]   → node_id  (id-based, NEW)

Org:
  id, type, domain, is_internal, person_count

Keyword:
  id, type, keyword, email_count

EDGE SCHEMAS (key fields per edge type)
----------------------------------------
SENT:             id, type, source(Person), target(Email),
                  timestamp, is_thread_starter, is_reply, is_forward,
                  recipient_count, thread_id, is_synthetic

TO / CC:          id, type, source(Email), target(Person),
                  timestamp, recipient_role, is_internal,
                  interaction_count, is_frequent

BCC:              id, type, source(Email), target(Person),
                  timestamp, recipient_role("hidden"), is_internal,
                  interaction_count, is_frequent, shared_thread_count
                  [optional — only present when BCC data exists]

REPLIED_TO:       id, type, source(Email→reply), target(Email→parent),
                  timestamp, reply_delay_seconds, reply_delay_human,
                  parent_depth, child_depth, subject_changed, thread_id

SAME_THREAD:      id, type, source(Email), target(Thread),
                  depth, is_root, timestamp

FORWARDED_TO:     id, type, source(Email), target(Person),
                  timestamp, original_subject, original_sender, is_internal

COMMUNICATES_WITH: id, type, source(Person), target(Person),
                   weight, a_to_b, b_to_a, first_contact, last_contact,
                   active_months, peak_month, shared_thread_count,
                   topic_overlap        ← sorted list of shared topic_ids (NEW)

WORKS_WITH:       id, type, source(Person), target(Person),
                  weight, collaboration_score, reciprocity,
                  reciprocity_ratio, shared_thread_count,
                  first_contact, last_contact,
                  topic_overlap         ← sorted list of shared topic_ids (NEW)

SAME_DOMAIN:      id, type, source(Person), target(Org),
                  domain, is_internal

KEYWORD_MENTION:  id, type, source(Email), target(Keyword),
                  keyword, timestamp

DISCUSSES_TOPIC:  id, type, source(Email), target(Topic),
                  topic_id, label, topic_keywords, is_primary, is_canonical,
                  timestamp, is_internal

PERSON_INTEREST_TOPIC: id, type, source(Person), target(Topic),
                        topic_id, label, keywords, is_canonical,
                        weight, as_sender, as_recipient,
                        peak_month, topic_rank

INDEXES BUILT
-------------
Hash indexes (O(1) exact lookup):
  self.nodes{}              node_id → node dict
  self.edges{}              edge_id → edge dict
  self.type_index{}         node_type → set of node_ids
  self.edge_type_index{}    edge_type → set of edge_ids
  self.email_to_person{}    "alice@enron.com" → "p_alice@enron.com"
  self.thread_index{}       thread_id → [email_node_ids]
  self.domain_index{}       "enron.com" → [person_node_ids]
  self.topic_index{}        "energy trading" → topic_node_id  (label-keyed)
  self.topic_id_index{}     "canon_00042_energy" → topic_node_id  (id-keyed, NEW)
  self.keyword_index{}      "california" → "kw_california"
  self.sender_index{}       person_node_id → [email_node_ids they sent]
  self.comm_pair_index{}    (pid_a, pid_b) → edge_id  (NEW, canonical pair key)
  self.works_pair_index{}   (pid_a, pid_b) → edge_id  (NEW)
  self.parent_to_children{} parent_email_id → [child_email_ids]  (NEW)
  self._threads_with_drift  set of thread_ids where topic_drift=True  (NEW)
  self.person_interest_index{} person_id → [edge_dict, ...]  (Issue 2)
  self.topic_interest_index{}  topic_node_id → [edge_dict, ...]  (Issue 2)
  self._external_recipient_email_ids  set of email_ids with external recips  (Issue 4)
  self._internal_recipient_email_ids  set of email_ids with internal recips  (Issue 4)

Adjacency lists (O(degree) traversal):
  self.adj{}                node_id → [(edge_id, neighbor_id, edge_type)]
  self.rev_adj{}            node_id → [(edge_id, neighbor_id, edge_type)]

Sorted lists (O(1) ranking, O(log n) date range):
  self._persons_by_sent[]      person_ids sorted by sent_count DESC  (real only, Issue 1)
  self._persons_by_received[]  person_ids sorted by received_count DESC  (real only, Issue 1)
  self._persons_by_degree[]    person_ids sorted by comm-degree DESC  (real only, Issue 1)
  self._threads_by_size[]      thread_ids sorted by size DESC
  self._email_timestamps[]     ISO timestamp strings, sorted ASC (parallel)
  self._email_ids_sorted[]     email_ids matching above timestamps (parallel)
"""

import json
import os
import time
import bisect
from collections import defaultdict


# ── Configuration ──────────────────────────────────────────────────────────────
# graph_data/ must be in the same directory as this script.
GRAPH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_data")


# ══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════════

def _read_jsonl(path: str):
    """
    Yield one parsed dict per line from a JSONL file.
    Silently skips the file if missing; skips malformed lines.
    """
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if raw:
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError:
                    continue


def _p(filename: str) -> str:
    """Return full path for a filename inside GRAPH_DIR."""
    return os.path.join(GRAPH_DIR, filename)


def _infer_type_from_id(node_id: str) -> str:
    """
    Guess node type from the ID prefix convention used in Stage 1.
      p_       → Person
      org_     → Org
      kw_      → Keyword
      topic_   → Topic
      thread_  → Thread
      email_   → Email
    """
    if node_id.startswith("p_"):       return "Person"
    if node_id.startswith("org_"):     return "Org"
    if node_id.startswith("kw_"):      return "Keyword"
    if node_id.startswith("topic_"):   return "Topic"
    if node_id.startswith("thread_"):  return "Thread"
    if node_id.startswith("email_"):   return "Email"
    return "Unknown"


# ══════════════════════════════════════════════════════════════════════════════
# GraphEngine
# ══════════════════════════════════════════════════════════════════════════════

class GraphEngine:
    """
    In-memory property graph for the Enron email corpus.

    Call get_engine() to get the singleton instance.
    The constructor runs all four loading passes automatically.
    After __init__ returns the engine is fully ready — all indexes built.
    """

    def __init__(self):

        # ── HASH INDEXES: core stores ─────────────────────────────────────────
        # Every node and every edge from every JSONL file lands here.
        # Key = string ID from the file. Value = full dict as-is.
        # Lookup by ID: O(1).
        self.nodes: dict[str, dict] = {}
        self.edges: dict[str, dict] = {}

        # ── HASH INDEXES: type grouping ───────────────────────────────────────
        # type_index["Person"]     → set of all Person node IDs
        # type_index["Email"]      → set of all Email node IDs   etc.
        # edge_type_index["SENT"]  → set of all SENT edge IDs    etc.
        # Built during loading. Used by Stage 3 to scope queries by type.
        self.type_index:      dict[str, set] = defaultdict(set)
        self.edge_type_index: dict[str, set] = defaultdict(set)

        # ── ADJACENCY LISTS: graph traversal ──────────────────────────────────
        # adj[node_id]     = [(edge_id, neighbor_id, edge_type), ...]
        # rev_adj[node_id] = [(edge_id, neighbor_id, edge_type), ...]
        #
        # adj      answers: "what edges leave this node?"   (forward)
        # rev_adj  answers: "what edges arrive at this node?" (reverse)
        #
        # Without rev_adj: "who emailed Bob?" requires scanning ALL edges.
        # With rev_adj: cost = O(degree of Bob). Same principle as Neo4j's
        # doubly-linked edge chain.
        #
        # edge_type stored in each tuple so traversal can filter by type
        # without a separate self.edges lookup per entry.
        self.adj:     dict[str, list] = defaultdict(list)
        self.rev_adj: dict[str, list] = defaultdict(list)

        # ── HASH INDEXES: property lookups ────────────────────────────────────
        # Built in Pass 3. Each answers one specific lookup in O(1).

        # "ken.lay@enron.com"  → "p_ken.lay@enron.com"
        self.email_to_person: dict[str, str] = {}

        # "thread_abc123"  → ["email_001", "email_002", ...]
        self.thread_index: dict[str, list] = defaultdict(list)

        # "enron.com"  → ["p_alice@enron.com", "p_bob@enron.com", ...]
        self.domain_index: dict[str, list] = defaultdict(list)

        # "energy trading" (lowercased)  → ["topic_energy_trading_001", "topic_energy_trading_002", ...]
        # FIX: changed from dict[str, str] to dict[str, list[str]] so that multiple
        # canonical clusters that share the same human-readable label (e.g. eight
        # separate "California Energy Crisis" clusters) are ALL reachable by label.
        # get_topic(label) returns the largest-cluster node; get_all_topic_ids_by_label(label)
        # returns every node_id for the label so callers can union their posting lists.
        self.topic_index: dict[str, list] = defaultdict(list)

        # topic_id (canonical or raw) → topic node_id  (NEW)
        # Stable ID-based lookup. Needed because new edges carry topic_id
        # as the join key, not label. O(1).
        self.topic_id_index: dict[str, str] = {}

        # "california" (lowercased)  → "kw_california"
        # Same inverted index pattern:
        #   keyword_index["california"] → "kw_california"
        #   rev_adj["kw_california"] filtered for KEYWORD_MENTION = posting list
        self.keyword_index: dict[str, str] = {}

        # ── HASH INDEX: sender lookup ─────────────────────────────────────────
        # "p_ken.lay@enron.com"  → ["email_001", "email_007", ...]
        # Built INLINE during Pass 2 while reading edges_sent.jsonl.
        # Avoids walking adj[person] and filtering for SENT edges every time.
        self.sender_index: dict[str, list] = defaultdict(list)

        # ── HASH INDEXES: pair lookups (NEW) ──────────────────────────────────
        # canonical pair key = (min_pid, max_pid) — direction-independent
        # comm_pair_index[(a,b)]  → edge_id for COMMUNICATES_WITH
        # works_pair_index[(a,b)] → edge_id for WORKS_WITH
        # Built INLINE during Pass 2.
        self.comm_pair_index:  dict[tuple, str] = {}
        self.works_pair_index: dict[tuple, str] = {}

        # ── HASH INDEX: thread reply-tree (NEW) ───────────────────────────────
        # parent_email_id → [child_email_ids]
        # Built INLINE during Pass 2 from REPLIED_TO edges.
        self.parent_to_children: dict[str, list] = defaultdict(list)

        # ── SET: topic-drift threads (NEW) ────────────────────────────────────
        # Set of thread_ids where topic_drift=True. Built in Pass 3.
        self._threads_with_drift: set = set()

        # ── DEDICATED INDEXES: PERSON_INTEREST_TOPIC (Issue 2) ───────────────
        # Built INLINE during Pass 2 while reading edges_person_interest_topic.
        # Avoids filtering rev_adj for this central edge family.
        # person_interest_index[person_id] → [edge_dict, ...]
        # topic_interest_index[topic_node_id] → [edge_dict, ...]
        self.person_interest_index: dict[str, list] = defaultdict(list)
        self.topic_interest_index:  dict[str, list] = defaultdict(list)

        # ── SETS: pre-built email recipient filters (Issue 4) ─────────────────
        # Built in Pass 3. O(1) membership test, avoids per-call O(|Email|) scan.
        self._external_recipient_email_ids: set = set()
        self._internal_recipient_email_ids: set = set()

        # ── SORTED LISTS: ranking and date range ──────────────────────────────
        # Built at end of Pass 3. Sorted once at load, used as O(1) slices.
        #
        # sent_count, received_count, size are all pre-computed by nodes.py —
        # we sort an existing field, not recompute it.

        # Parallel email lists — index i in both = same email, sorted ASC by ts.
        # ISO-8601 strings sort correctly as plain strings, no datetime needed.
        self._email_timestamps:  list[str] = []
        self._email_ids_sorted:  list[str] = []

        # Person IDs sorted by activity
        self._persons_by_sent:     list[str] = []  # DESC by sent_count
        self._persons_by_received: list[str] = []  # DESC by received_count
        self._persons_by_degree:   list[str] = []  # DESC by comm-degree (Pass 4)

        # Thread IDs sorted by email count
        self._threads_by_size: list[str] = []  # DESC by size

        # ── Run all four loading passes ───────────────────────────────────────
        t0 = time.perf_counter()
        self._pass1_load_nodes()
        self._pass2_load_edges()
        self._pass3_build_property_indexes()
        self._pass4_build_degree_index()
        elapsed = time.perf_counter() - t0
        self._print_boot_summary(elapsed)


    # ══════════════════════════════════════════════════════════════════════════
    # PASS 1 — Load node files
    # Populates: self.nodes, self.type_index
    # ══════════════════════════════════════════════════════════════════════════

    def _pass1_load_nodes(self):
        """
        Read every node JSONL file.
        All six files are now REQUIRED — nodes.py produces them all in one run.
        nodes_topic.jsonl is no longer optional since topic extraction is
        integrated directly into nodes.py (not a separate patch step).
        edges_bcc.jsonl is the only optional edge (dropped in most runs).
        """
        required_node_files = [
            "nodes_person.jsonl",
            "nodes_email.jsonl",
            "nodes_thread.jsonl",
            "nodes_topic.jsonl",    # FIX 1: moved from optional → required
            "nodes_org.jsonl",
            "nodes_keyword.jsonl",
        ]
        # Nothing optional at node level anymore
        optional_node_files: list[str] = []

        print("[GraphEngine] Pass 1 — loading nodes...")
        for fname in required_node_files:
            self._load_node_file(fname, required=True)
        for fname in optional_node_files:
            self._load_node_file(fname, required=False)

    def _load_node_file(self, fname: str, required: bool):
        path = _p(fname)
        if not os.path.exists(path):
            status = "[WARN] missing required" if required else "[SKIP] optional"
            print(f"  {status}: {fname}")
            return

        count = 0
        for rec in _read_jsonl(path):
            nid = rec.get("id")
            if not nid:
                continue
            self.nodes[nid] = rec
            self.type_index[rec.get("type", "Unknown")].add(nid)
            count += 1

        print(f"  {count:>9,}  <-- {fname}")


    # ══════════════════════════════════════════════════════════════════════════
    # PASS 2 — Load edge files
    # Populates: self.edges, self.adj, self.rev_adj,
    #            self.edge_type_index, self.sender_index
    # ══════════════════════════════════════════════════════════════════════════

    def _pass2_load_edges(self):
        """
        Read every edge JSONL file.
        Topic edges are now required (produced in same run as nodes).
        edges_bcc.jsonl is optional — dropped intentionally in most runs.
        """
        required_edge_files = [
            "edges_sent.jsonl",
            "edges_to.jsonl",
            "edges_cc.jsonl",
            "edges_replied_to.jsonl",
            "edges_same_thread.jsonl",
            "edges_forwarded_to.jsonl",
            "edges_communicates_with.jsonl",
            "edges_works_with.jsonl",
            "edges_same_domain.jsonl",
            "edges_keyword_mention.jsonl",
            "edges_discusses_topic.jsonl",        # FIX 2: moved from optional → required
            "edges_person_interest_topic.jsonl",  # FIX 2: moved from optional → required
        ]
        optional_edge_files = [
            "edges_bcc.jsonl",   # intentionally dropped — kept optional in case present
        ]

        print("[GraphEngine] Pass 2 — loading edges...")
        for fname in required_edge_files:
            print(f"  loading {fname} ...")
            self._load_edge_file(fname, required=True)
        for fname in optional_edge_files:
            print(f"  loading {fname} ...")
            self._load_edge_file(fname, required=False)

    def _load_edge_file(self, fname: str, required: bool):
        path = _p(fname)
        if not os.path.exists(path):
            status = "[WARN] missing required" if required else "[SKIP] optional"
            print(f"  {status}: {fname}")
            return

        count = 0
        for rec in _read_jsonl(path):
            eid   = rec.get("id")
            src   = rec.get("source")
            tgt   = rec.get("target")
            etype = rec.get("type", "UNKNOWN")

            if not (eid and src and tgt):
                continue

            # Hash index: store the full edge dict
            self.edges[eid] = rec
            self.edge_type_index[etype].add(eid)

            # Adjacency list: forward edge  src → tgt
            # Adjacency list: reverse edge  tgt → src
            # Tuple format: (edge_id, neighbor_id, edge_type)
            # edge_type in tuple = traversal can filter without extra lookup
            self.adj[src].append((eid, tgt, etype))
            self.rev_adj[tgt].append((eid, src, etype))

            # Sender index: built inline while reading SENT edges.
            # person_id → [email_ids they sent]
            if etype == "SENT":
                self.sender_index[src].append(tgt)

            # Pair indexes: built inline for COMMUNICATES_WITH and WORKS_WITH.
            # canonical key = (min_pid, max_pid) so direction is irrelevant.
            elif etype == "COMMUNICATES_WITH":
                pair_key = (min(src, tgt), max(src, tgt))
                self.comm_pair_index[pair_key] = eid

            elif etype == "WORKS_WITH":
                pair_key = (min(src, tgt), max(src, tgt))
                self.works_pair_index[pair_key] = eid

            # Reply-tree index: built inline from REPLIED_TO edges.
            # parent_to_children[parent_id] → [child_ids]
            elif etype == "REPLIED_TO":
                # REPLIED_TO: source=child_email, target=parent_email
                self.parent_to_children[tgt].append(src)

            # PERSON_INTEREST_TOPIC dedicated indexes (Issue 2):
            # person_interest_index[person_id]   → [edge_dict, ...]
            # topic_interest_index[topic_node_id] → [edge_dict, ...]
            # Built inline to avoid per-query rev_adj filtering for this
            # central edge family.
            elif etype == "PERSON_INTEREST_TOPIC":
                self.person_interest_index[src].append(rec)
                self.topic_interest_index[tgt].append(rec)

            # Stub guard: if an edge references a node not in self.nodes,
            # create a minimal stub so adj lookups never crash.
            # Should not happen normally but guards against data gaps.
            for node_id in (src, tgt):
                if node_id not in self.nodes:
                    stub_type = _infer_type_from_id(node_id)
                    self.nodes[node_id] = {
                        "id":    node_id,
                        "type":  stub_type,
                        "_stub": True,
                    }
                    self.type_index[stub_type].add(node_id)

            count += 1
            if count % 500000 == 0:
                print(f"    {fname}: {count:,} edges loaded...")

        print(f"  {count:>9,}  <-- {fname}")


    # ══════════════════════════════════════════════════════════════════════════
    # PASS 3 — Build property indexes and sorted lists
    # Populates: email_to_person, thread_index, domain_index,
    #            topic_index, keyword_index,
    #            _email_timestamps, _email_ids_sorted,
    #            _persons_by_sent, _persons_by_received, _threads_by_size
    # ══════════════════════════════════════════════════════════════════════════

    def _pass3_build_property_indexes(self):
        """
        Single scan over self.nodes (fully populated from Pass 1 + stubs
        from Pass 2). Builds all property hash indexes and sorted lists.

        One scan is cheaper than N per-file scans because nodes from
        different files all contribute to the same indexes.
        """
        print("[GraphEngine] Pass 3 — building property indexes...")

        person_ids:       list[str]   = []
        thread_ids:       list[str]   = []
        email_date_pairs: list[tuple] = []   # (timestamp_str, email_id)

        for nid, node in self.nodes.items():

            # Skip stubs — created as guards in Pass 2, no real properties.
            if node.get("_stub"):
                continue

            ntype = node.get("type")

            # ── Person ────────────────────────────────────────────────────────
            if ntype == "Person":
                email = node.get("email", "")
                if email:
                    self.email_to_person[email] = nid
                domain = node.get("domain", "")
                if domain:
                    self.domain_index[domain].append(nid)
                person_ids.append(nid)

            # ── Email ─────────────────────────────────────────────────────────
            elif ntype == "Email":
                thread_id = node.get("thread_id", "")
                if thread_id:
                    self.thread_index[thread_id].append(nid)
                ts = node.get("timestamp", "")
                if ts:
                    email_date_pairs.append((ts, nid))
                # Recipient-type sets (Issue 4): O(1) membership later.
                if node.get("has_external_recipient", False):
                    self._external_recipient_email_ids.add(nid)
                if node.get("has_internal_recipient", False):
                    self._internal_recipient_email_ids.add(nid)

            # ── Topic ─────────────────────────────────────────────────────────
            elif ntype == "Topic":
                # FIX 3: field is confirmed as "topic_label" from new nodes.py
                # Old code had: node.get("label") or node.get("topic_label","")
                # New nodes.py always writes "topic_label" — use it directly.
                label = node.get("topic_label", "")
                if label:
                    # FIX: append to list so all clusters sharing a label are kept.
                    # Previously: self.topic_index[label.lower()] = nid  ← last-write-wins bug
                    self.topic_index[label.lower()].append(nid)

                # topic_id_index: stable ID-based lookup (NEW)
                # canonical_topic_id or raw topic_id → node_id
                tid = node.get("topic_id", "")
                if tid:
                    self.topic_id_index[tid] = nid

            # ── Keyword ───────────────────────────────────────────────────────
            elif ntype == "Keyword":
                kw = node.get("keyword", "")
                if kw:
                    # Hash index: keyword string (lowercased) → kw node_id
                    # Same inverted index pattern as Topic.
                    self.keyword_index[kw.lower()] = nid

            # ── Thread ────────────────────────────────────────────────────────
            elif ntype == "Thread":
                thread_ids.append(nid)
                # topic_drift set: O(1) membership test later (NEW)
                if node.get("topic_drift"):
                    self._threads_with_drift.add(nid)

        # ── SORTED LIST: email timeline ───────────────────────────────────────
        # Sort once. bisect on _email_timestamps for date-range queries.
        # _email_timestamps[i] and _email_ids_sorted[i] = same email (parallel).
        email_date_pairs.sort(key=lambda x: x[0])
        self._email_timestamps = [ts  for ts, _   in email_date_pairs]
        self._email_ids_sorted = [eid for _,  eid in email_date_pairs]

        # ── SORTED LISTS: person ranking ──────────────────────────────────────
        # Sort once. top_senders(N) = _persons_by_sent[:N]  →  O(1).
        # Issue 1: pre-filter to exclude synthetic_only persons so the sorted
        # lists are clean at build time — no per-call overhead in slice methods.
        real_person_ids = [
            pid for pid in person_ids
            if not self.nodes[pid].get("synthetic_only", False)
        ]
        self._persons_by_sent = sorted(
            real_person_ids,
            key=lambda pid: self.nodes[pid].get("sent_count", 0),
            reverse=True,
        )
        self._persons_by_received = sorted(
            real_person_ids,
            key=lambda pid: self.nodes[pid].get("received_count", 0),
            reverse=True,
        )

        # ── SORTED LIST: thread ranking ───────────────────────────────────────
        # Thread.size pre-computed by nodes.py. Sort once, slice forever.
        self._threads_by_size = sorted(
            thread_ids,
            key=lambda tid: self.nodes[tid].get("size", 0),
            reverse=True,
        )

        print(f"  email_to_person  : {len(self.email_to_person):,} entries")
        print(f"  thread_index     : {len(self.thread_index):,} threads")
        print(f"  domain_index     : {len(self.domain_index):,} domains")
        print(f"  topic_index      : {len(self.topic_index):,} topics (label-keyed)")
        print(f"  topic_id_index   : {len(self.topic_id_index):,} topics (id-keyed)")
        print(f"  keyword_index    : {len(self.keyword_index):,} keywords")
        print(f"  sender_index     : {len(self.sender_index):,} senders")
        print(f"  comm_pair_index  : {len(self.comm_pair_index):,} pairs")
        print(f"  works_pair_index : {len(self.works_pair_index):,} pairs")
        print(f"  parent→children  : {len(self.parent_to_children):,} parents")
        print(f"  drift threads    : {len(self._threads_with_drift):,}")
        print(f"  ext recip emails : {len(self._external_recipient_email_ids):,} (Issue 4)")
        print(f"  int recip emails : {len(self._internal_recipient_email_ids):,} (Issue 4)")
        print(f"  emails_by_date   : {len(self._email_timestamps):,} emails indexed")
        print(f"  persons_by_sent  : {len(self._persons_by_sent):,} persons ranked (real only)")
        print(f"  threads_by_size  : {len(self._threads_by_size):,} threads ranked")


    # ══════════════════════════════════════════════════════════════════════════
    # PASS 4 — Build communication-degree sorted list
    # Populates: self._persons_by_degree
    #
    # Separate from Pass 3 because it reads edge_type_index["COMMUNICATES_WITH"]
    # which is only fully built after Pass 2 completes.
    #
    # Also writes a "degree" field directly onto each Person node dict so
    # Stage 3 can read it without recomputing.
    #
    # _persons_by_degree is used by Stage 4 for HNSW layering and ANNOY tree.
    # ══════════════════════════════════════════════════════════════════════════

    def _pass4_build_degree_index(self):
        """
        Compute COMMUNICATES_WITH degree per Person node.
        Degree = number of unique partners this person has a COMMUNICATES_WITH
        edge to (counted in both directions).
        """
        print("[GraphEngine] Pass 4 — building degree index...")

        comm_eids = self.edge_type_index.get("COMMUNICATES_WITH", set())
        degree: dict[str, int] = defaultdict(int)

        for eid in comm_eids:
            edge = self.edges.get(eid)
            if not edge:
                continue
            degree[edge["source"]] += 1
            degree[edge["target"]] += 1

        # Write degree back onto each Person node so Stage 3 can read it
        for pid, deg in degree.items():
            if pid in self.nodes:
                self.nodes[pid]["degree"] = deg

        # Sort all person IDs by degree descending.
        # Issue 1: pre-filter to exclude synthetic_only so the sorted list is
        # clean — consistent with _persons_by_sent / _persons_by_received.
        person_ids = [
            pid for pid in self.type_index.get("Person", set())
            if not self.nodes.get(pid, {}).get("synthetic_only", False)
        ]
        self._persons_by_degree = sorted(
            person_ids,
            key=lambda pid: degree.get(pid, 0),
            reverse=True,
        )

        print(f"  persons_by_degree: {len(self._persons_by_degree):,} persons ranked")
        if self._persons_by_degree:
            top_pid  = self._persons_by_degree[0]
            top_node = self.nodes.get(top_pid, {})
            print(f"  highest degree   : {top_node.get('name', top_pid)} "
                  f"({degree.get(top_pid, 0)} unique partners)")


    # ══════════════════════════════════════════════════════════════════════════
    # BOOT SUMMARY
    # ══════════════════════════════════════════════════════════════════════════

    def _print_boot_summary(self, elapsed: float):
        print(f"\n[GraphEngine] Ready in {elapsed:.2f}s")
        print(f"  Total nodes : {len(self.nodes):,}")
        print(f"  Total edges : {len(self.edges):,}")
        print()
        print("  Node type breakdown:")
        for ntype, ids in sorted(self.type_index.items()):
            print(f"    {ntype:<16}: {len(ids):>9,}")
        print()
        print("  Edge type breakdown:")
        for etype, ids in sorted(self.edge_type_index.items()):
            print(f"    {etype:<30}: {len(ids):>9,}")


    # ══════════════════════════════════════════════════════════════════════════
    # RAW DATA ACCESS — the only public interface of Stage 2
    #
    # These methods are called by Stage 3 (QueryDispatcher).
    # They return raw data — no formatting, no subgraph packaging.
    # Each method documents: which index it hits, what it returns,
    # which Stage 3 queries use it.
    # ══════════════════════════════════════════════════════════════════════════

    # ── Single node lookups (Hash index — O(1)) ───────────────────────────────

    def get_node(self, node_id: str) -> dict | None:
        """
        Return the full node dict for any node_id. O(1).
        Used by: every query that needs to hydrate a node by ID.
        """
        return self.nodes.get(node_id)

    def get_edge(self, edge_id: str) -> dict | None:
        """Return the full edge dict for any edge_id. O(1)."""
        return self.edges.get(edge_id)

    def get_person_by_email(self, email: str) -> dict | None:
        """
        Return Person node dict for an email address string.
        Index: email_to_person → nodes. Two O(1) lookups.
        Used by: Q1, all PATH queries, FREQUENT_COLLABORATORS, etc.
        """
        email = email.strip().lower()
        nid   = self.email_to_person.get(email)
        return self.nodes.get(nid) if nid else None

    def get_person_id_by_email(self, email: str) -> str | None:
        """
        Return just the node_id for an email address string. O(1).
        Used by Stage 3 BFS/DFS when only the ID is needed.
        """
        return self.email_to_person.get(email.strip().lower())

    def get_thread(self, thread_id: str) -> dict | None:
        """
        Return Thread node dict. O(1).
        Used by: Q5, Q9, Q28, Q29, Q30, Q31, Q32.
        """
        node = self.nodes.get(thread_id)
        return node if node and node.get("type") == "Thread" else None

    def get_email(self, email_id: str) -> dict | None:
        """Return Email node dict. O(1)."""
        node = self.nodes.get(email_id)
        return node if node and node.get("type") == "Email" else None

    def get_topic(self, label: str) -> dict | None:
        """
        Return the single best Topic node for a label string.
        "Best" = largest cluster_size so the most representative cluster is
        used when a caller only needs one node (e.g. _topic_probe_vector).

        For queries that must cover ALL clusters sharing a label use
        get_all_topic_ids_by_label() instead.
        """
        nids = self.topic_index.get(label.strip().lower(), [])
        if not nids:
            return None
        # Pick the node with the highest cluster_size (most emails in cluster).
        # Fall back to first entry if cluster_size is absent (raw topics).
        best = max(
            (self.nodes[nid] for nid in nids if nid in self.nodes),
            key=lambda n: n.get("cluster_size") or 0,
            default=None,
        )
        return best

    def get_all_topic_ids_by_label(self, label: str) -> list[str]:
        """
        Return every topic_id whose topic_label matches *label* (case-insensitive).
        Multiple canonical clusters can share the same human label (e.g. eight
        separate "California Energy Crisis" clusters).  This method returns ALL
        of them so query handlers can union their posting lists.
        """
        nids = self.topic_index.get(label.strip().lower(), [])
        result = []
        for nid in nids:
            node = self.nodes.get(nid)
            if node:
                tid = node.get("topic_id", "")
                if tid:
                    result.append(tid)
        return result

    def get_keyword(self, keyword: str) -> dict | None:
        """
        Return Keyword node dict. Two O(1) lookups.
        Index: keyword_index → nodes.
        Used by: Q16, Q17.
        """
        nid = self.keyword_index.get(keyword.strip().lower())
        return self.nodes.get(nid) if nid else None

    def get_org(self, domain: str) -> dict | None:
        """
        Return Org node dict for a domain string. O(1).
        Used by: Q25 (external persons grouped by org).
        """
        return self.nodes.get(f"org_{domain.lower()}")

    def get_all_topics(self) -> list[dict]:
        """
        Return all Topic node dicts.
        Used by: Q19 (TOP_TOPICS), Q20 iteration.
        """
        return [
            self.nodes[nid]
            for nid in self.type_index.get("Topic", set())
            if not self.nodes[nid].get("_stub")
        ]

    def get_all_keywords(self) -> list[dict]:
        """
        Return all Keyword node dicts.
        Used by: Q20 (TOP_KEYWORDS).
        """
        return [
            self.nodes[nid]
            for nid in self.type_index.get("Keyword", set())
            if not self.nodes[nid].get("_stub")
        ]

    # ── Multi-node lookups (Hash index + type_index) ──────────────────────────

    def get_nodes_by_type(self, node_type: str) -> set:
        """
        Return set of all node IDs of a given type. O(1).
        Prefer the sorted lists for large types (Person, Email, Thread).
        Used by: Stage 3 for type-scoped scans.
        """
        return self.type_index.get(node_type, set())

    def get_edges_by_type(self, edge_type: str) -> set:
        """Return set of all edge IDs of a given type. O(1)."""
        return self.edge_type_index.get(edge_type, set())

    def get_emails_in_thread(self, thread_id: str) -> list[dict]:
        """
        Return all Email nodes in a thread, sorted by timestamp.
        Index: thread_index → nodes. O(1) + O(k log k).
        Used by: Q9, Q28, Q29, Q30.
        """
        email_ids = self.thread_index.get(thread_id, [])
        emails    = [self.nodes[eid] for eid in email_ids if eid in self.nodes]
        emails.sort(key=lambda e: e.get("timestamp") or "")
        return emails

    def get_sent_emails(self, person_node_id: str) -> list[str]:
        """
        Return list of email_ids that a Person sent. O(1).
        Index: sender_index.
        Returns IDs only — caller hydrates if needed.
        Used by: filter_emails(sender=...), threads_involving, Q17 date range.
        """
        return self.sender_index.get(person_node_id, [])

    def get_persons_in_domain(self, domain: str) -> list[dict]:
        """
        Return all Person nodes with a given domain. O(1) + O(k).
        Index: domain_index.
        Used by: Q24 (internal), Q25 (external), Stage 4 ScaNN clustering.
        """
        pids = self.domain_index.get(domain.lower(), [])
        return [self.nodes[pid] for pid in pids if pid in self.nodes]

    # ── Adjacency access (Adjacency list — O(degree)) ─────────────────────────

    def get_neighbors(
        self,
        node_id:    str,
        edge_types: list[str] | None = None,
        direction:  str              = "out",
    ) -> list[tuple]:
        """
        Return adjacency list entries for a node.
        Each entry is a tuple: (edge_id, neighbor_node_id, edge_type)

        direction="out"  → self.adj[node_id]     (edges leaving)
        direction="in"   → self.rev_adj[node_id] (edges arriving)
        direction="both" → both

        edge_types: if given, only return entries where type is in the list.
        Cost: O(degree). Does NOT scan all edges.
        Used by: Stage 3 expand(), BFS/DFS traversal.
        Returns raw tuples — Stage 3 hydrates as needed.
        """
        et_set  = set(edge_types) if edge_types else None
        results = []

        if direction in ("out", "both"):
            for entry in self.adj.get(node_id, []):
                if et_set is None or entry[2] in et_set:
                    results.append(entry)

        if direction in ("in", "both"):
            for entry in self.rev_adj.get(node_id, []):
                if et_set is None or entry[2] in et_set:
                    results.append(entry)

        return results

    def get_forward_adj(self, node_id: str) -> list[tuple]:
        """
        Raw forward adjacency list: [(edge_id, neighbor_id, edge_type), ...]
        O(1) dict lookup. Used by Stage 3 BFS inner loop.
        """
        return self.adj.get(node_id, [])

    def get_reverse_adj(self, node_id: str) -> list[tuple]:
        """
        Raw reverse adjacency list. O(1) dict lookup.
        Used to answer "who emailed X?", "which emails discuss topic Y?" etc.
        """
        return self.rev_adj.get(node_id, [])

    # ── Inverted index access (topic / keyword posting lists) ─────────────────

    def get_emails_by_topic(self, topic_label: str) -> list[str]:
        """
        Return list of email_ids that discuss a topic.
        Unions results across ALL canonical clusters that share topic_label so
        that multi-cluster labels (e.g. "California Energy Crisis") return the
        full result set instead of only the last-loaded cluster.
        Index: topic_index → rev_adj filtered for DISCUSSES_TOPIC.
        Used by: Q14, Q15, Q18.
        """
        ids: set[str] = set()
        for tid in self.get_all_topic_ids_by_label(topic_label):
            topic_node = self.get_topic_by_id(tid)
            if topic_node:
                ids.update(
                    src for (_, src, et) in self.rev_adj.get(topic_node["id"], [])
                    if et == "DISCUSSES_TOPIC"
                )
        return list(ids)

    def get_persons_by_topic(self, topic_label: str) -> list[tuple]:
        """
        Return list of (person_node_id, edge_dict) for persons interested in a
        topic via PERSON_INTEREST_TOPIC edges.
        Unions across ALL canonical clusters sharing topic_label.
        Used by: Q15, Q18 (WHO_DISCUSSES).
        """
        seen: dict[str, dict] = {}   # person_node_id → best-weight edge
        for tid in self.get_all_topic_ids_by_label(topic_label):
            topic_node = self.get_topic_by_id(tid)
            if not topic_node:
                continue
            for edge in self.topic_interest_index.get(topic_node["id"], []):
                pid = edge.get("source")
                if pid and (pid not in seen or edge.get("weight", 0) > seen[pid].get("weight", 0)):
                    seen[pid] = edge
        return list(seen.items())

    def get_emails_by_keyword(self, keyword: str) -> list[str]:
        """
        Return list of email_ids that mention a keyword. O(1) + O(k).
        Index: keyword_index → rev_adj filtered for KEYWORD_MENTION.
        Used by: Q16, Q17.
        Returns IDs only.
        """
        kw_node = self.get_keyword(keyword)
        if not kw_node:
            return []
        return [
            src for (_, src, et) in self.rev_adj.get(kw_node["id"], [])
            if et == "KEYWORD_MENTION"
        ]

    # ── Topic: ID-based accessors (NEW) ──────────────────────────────────────

    def get_topic_by_id(self, topic_id: str) -> dict | None:
        """
        Return Topic node dict by its topic_id (canonical or raw). O(1).
        Index: topic_id_index.
        Preferred over get_topic(label) when a topic_id is already known,
        because IDs are stable across pipeline runs; labels may change.
        Used by: all canonical-topic-aware queries.
        """
        nid = self.topic_id_index.get(topic_id)
        return self.nodes.get(nid) if nid else None

    def get_emails_by_topic_id(self, topic_id: str) -> list[str]:
        """
        Return list of email_ids that discuss a topic identified by topic_id.
        O(1) + O(k). Index: topic_id_index → rev_adj[topic_node_id].
        Stable alternative to get_emails_by_topic(label).
        Used by: canonical-topic email filters, Q14/Q15/Q18 variants.
        Returns IDs only.
        """
        topic_node = self.get_topic_by_id(topic_id)
        if not topic_node:
            return []
        return [
            src for (_, src, et) in self.rev_adj.get(topic_node["id"], [])
            if et == "DISCUSSES_TOPIC"
        ]

    def get_persons_by_topic_id(self, topic_id: str) -> list[tuple]:
        """
        Return list of (person_node_id, edge_dict) for persons with a
        PERSON_INTEREST_TOPIC edge to this topic_id. O(1) + O(k).
        Index: topic_id_index → topic_interest_index (Issue 2).
        Stable alternative to get_persons_by_topic(label).
        Used by: WHO_DISCUSSES, Q22, Q28.
        Returns (node_id, edge) tuples.
        """
        topic_node = self.get_topic_by_id(topic_id)
        if not topic_node:
            return []
        return [
            (edge.get("source"), edge)
            for edge in self.topic_interest_index.get(topic_node["id"], [])
        ]

    def get_topics_for_person(self, person_node_id: str) -> list[tuple]:
        """
        Return list of (topic_node_id, edge_dict) for all topics a person
        is interested in via PERSON_INTEREST_TOPIC edges. O(1) + O(k).
        Index: person_interest_index (Issue 2).
        Used by: topic-affinity queries, feature-vector hydration.
        Returns (topic_node_id, edge) tuples — caller hydrates topic nodes.
        """
        return [
            (edge.get("target"), edge)
            for edge in self.person_interest_index.get(person_node_id, [])
        ]

    # ── Person: feature vector and synthetic filter (NEW) ────────────────────

    def get_person_feature_vector(self, person_node_id: str) -> list[float] | None:
        """
        Return the 24-dim feature vector for a Person node, or None.
        Vector layout: [sent_norm, recv_norm, degree_norm, is_internal,
                        topic_affinity_0 .. topic_affinity_19]
        Source of truth for Stage 4 Annoy/VP-Tree index building.
        Used by: Q25-Q30 (similarity search).
        """
        node = self.nodes.get(person_node_id)
        if not node or node.get("type") != "Person":
            return None
        return node.get("feature_vector")

    def get_all_real_person_ids(self) -> list[str]:
        """
        Return person_ids where synthetic_only=False (i.e. appeared in at
        least one real, non-synthetic email). O(|Person|) first call.
        Excludes synthetic-only stubs so ranking queries aren't polluted.
        Used by: degree ranking, TOP_COMMUNICATORS, Annoy index building.
        """
        return [
            pid for pid in self.type_index.get("Person", set())
            if pid in self.nodes
            and not self.nodes[pid].get("_stub")
            and not self.nodes[pid].get("synthetic_only", False)
        ]

    # ── Email: recipient-type filters (NEW) ──────────────────────────────────

    def get_emails_with_external_recipients(self) -> list[str]:
        """
        Return email_ids where has_external_recipient=True. O(1).
        Index: _external_recipient_email_ids (built in Pass 3, Issue 4).
        Avoids O(|Email|) node scan on every call.
        Used by: RECIPIENT_TYPE external filters, Q-pattern external queries.
        Returns IDs only.
        """
        return list(self._external_recipient_email_ids)

    def get_emails_with_internal_recipients(self) -> list[str]:
        """
        Return email_ids where has_internal_recipient=True. O(1).
        Index: _internal_recipient_email_ids (built in Pass 3, Issue 4).
        Returns IDs only.
        """
        return list(self._internal_recipient_email_ids)

    # ── Thread: topic-drift accessor (NEW) ───────────────────────────────────

    def get_threads_with_topic_drift(self) -> list[dict]:
        """
        Return all Thread nodes where topic_drift=True. O(1) set lookup.
        Index: _threads_with_drift (built in Pass 3 from Thread.topic_drift).
        Used by: Q24 (LSH topic-drift query).
        """
        return [
            self.nodes[tid]
            for tid in self._threads_with_drift
            if tid in self.nodes
        ]

    # ── Communication pair lookups (NEW) ─────────────────────────────────────

    def get_comm_edge(self, pid_a: str, pid_b: str) -> dict | None:
        """
        Return the COMMUNICATES_WITH edge between two persons, or None.
        O(1). Index: comm_pair_index keyed by (min_pid, max_pid).
        Used by: pair-metadata lookups, no-direct-edge checks.
        """
        key = (min(pid_a, pid_b), max(pid_a, pid_b))
        eid = self.comm_pair_index.get(key)
        return self.edges.get(eid) if eid else None

    def get_works_edge(self, pid_a: str, pid_b: str) -> dict | None:
        """
        Return the WORKS_WITH edge between two persons, or None. O(1).
        Index: works_pair_index.
        """
        key = (min(pid_a, pid_b), max(pid_a, pid_b))
        eid = self.works_pair_index.get(key)
        return self.edges.get(eid) if eid else None

    # ── Thread reply-tree (NEW) ───────────────────────────────────────────────

    def get_children_of(self, email_id: str) -> list[str]:
        """
        Return direct child email_ids that replied to this email. O(1).
        Index: parent_to_children (built from REPLIED_TO edges in Pass 2).
        Used by: thread-tree traversal, reply-chain queries.
        Returns IDs only.
        """
        return self.parent_to_children.get(email_id, [])

    # ── Sorted list access (O(1) ranking, O(log n) date range) ───────────────

    def get_top_senders(self, limit: int = 20) -> list[dict]:
        """
        Top N persons by sent_count. O(1) slice.
        sent_count pre-computed by nodes.py.
        Used by: Q21 (TOP_COMMUNICATORS contribution).
        """
        return [
            self.nodes[pid]
            for pid in self._persons_by_sent[:limit]
            if pid in self.nodes
        ]

    def get_top_receivers(self, limit: int = 20) -> list[dict]:
        """Top N persons by received_count. O(1) slice."""
        return [
            self.nodes[pid]
            for pid in self._persons_by_received[:limit]
            if pid in self.nodes
        ]

    def get_top_connectors(self, limit: int = 20) -> list[dict]:
        """
        Top N persons by COMMUNICATES_WITH degree. O(1) slice.
        Used by: Q22 (MOST_CONNECTED), Stage 4 HNSW layer building.
        """
        return [
            self.nodes[pid]
            for pid in self._persons_by_degree[:limit]
            if pid in self.nodes
        ]

    def get_longest_threads(self, limit: int = 10) -> list[dict]:
        """
        Top N threads by email count. O(1) slice.
        Thread.size pre-computed by nodes.py.
        Used by: Q31 (LONGEST_THREADS).
        """
        return [
            self.nodes[tid]
            for tid in self._threads_by_size[:limit]
            if tid in self.nodes
        ]

    def get_emails_in_date_range(
        self,
        date_from: str,
        date_to:   str,
    ) -> list[str]:
        """
        Return email_ids with timestamp in [date_from, date_to]. O(log n + k).
        Index: binary search on _email_timestamps.

        Both args are ISO prefix strings: "2001-01-01" or "2001-01-01T10:00"
        The "\\xff" suffix on date_to includes all timestamps starting with
        date_to regardless of time component.

        Returns IDs only — caller hydrates as needed.
        Used by: Q16 (keyword + date), Q17 (multi-keyword).
        """
        lo = bisect.bisect_left( self._email_timestamps, date_from)
        hi = bisect.bisect_right(self._email_timestamps, date_to + "\xff")
        return self._email_ids_sorted[lo:hi]

    # ── Pre-sorted person lists (for Stage 4 algorithm indexes) ───────────────

    def get_persons_by_degree_rank(self) -> list[str]:
        """
        Full list of person_ids sorted by comm-degree descending.
        Used by Stage 4 to build HNSW layers and ANNOY feature tree.
        """
        return self._persons_by_degree

    def get_all_person_ids(self) -> list[str]:
        """
        List of all Person node IDs (unordered).
        Used by Stage 4 to build LSH buckets and ScaNN clusters.
        """
        return list(self.type_index.get("Person", set()))

    # ── Stats / diagnostics ───────────────────────────────────────────────────

    def stats(self) -> dict:
        """
        Return a summary dict of all index sizes.
        Used by FastAPI /stats endpoint (Stage 5).
        """
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "node_counts": {
                t: len(ids)
                for t, ids in self.type_index.items()
            },
            "edge_counts": {
                t: len(ids)
                for t, ids in self.edge_type_index.items()
            },
            "topics_loaded": len(self.topic_index) > 0,
            "indexes": {
                "email_to_person":     len(self.email_to_person),
                "thread_index":        len(self.thread_index),
                "domain_index":        len(self.domain_index),
                "topic_index":         len(self.topic_index),
                "topic_id_index":      len(self.topic_id_index),
                "keyword_index":       len(self.keyword_index),
                "sender_index":        len(self.sender_index),
                "comm_pair_index":     len(self.comm_pair_index),
                "works_pair_index":    len(self.works_pair_index),
                "parent_to_children":  len(self.parent_to_children),
                "drift_threads":       len(self._threads_with_drift),
                "person_interest_idx": len(self.person_interest_index),
                "topic_interest_idx":  len(self.topic_interest_index),
                "ext_recip_emails":    len(self._external_recipient_email_ids),
                "int_recip_emails":    len(self._internal_recipient_email_ids),
                "emails_by_date":      len(self._email_timestamps),
                "persons_by_sent":     len(self._persons_by_sent),
                "persons_by_degree":   len(self._persons_by_degree),
                "threads_by_size":     len(self._threads_by_size),
            },
        }


# ══════════════════════════════════════════════════════════════════════════════
# Singleton accessor
# ══════════════════════════════════════════════════════════════════════════════

_engine_instance: GraphEngine | None = None
_engine_lock = __import__("threading").Lock()


def get_engine() -> GraphEngine:
    """
    Return the singleton GraphEngine, constructing it on first call.

    Thread-safe: a lock prevents multiple concurrent requests from each
    triggering a full engine build (which would consume N x 2GB RAM).

    Stage 3 (query_parser.py) and Stage 5 (api.py) both import this.
    The engine is built once at server startup — every subsequent call
    returns the already-loaded instance instantly.

    Usage:
        from graph_engine import get_engine
        g = get_engine()
        node = g.get_person_by_email("ken.lay@enron.com")
    """
    global _engine_instance
    if _engine_instance is not None:
        return _engine_instance
    with _engine_lock:
        if _engine_instance is None:
            _engine_instance = GraphEngine()
    return _engine_instance


# ══════════════════════════════════════════════════════════════════════════════
# Smoke test — run directly to verify everything loaded correctly
# python graph_engine.py
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    g = get_engine()

    print("\n── Smoke tests ──────────────────────────────────────────────")

    # 1. Hash index: person by email
    person = g.get_person_by_email("ken.lay@enron.com")
    print(f"get_person_by_email  : {person.get('name') if person else 'NOT FOUND'}")

    # 2. Sorted list slice: top senders O(1)
    top5 = g.get_top_senders(limit=5)
    print(f"get_top_senders(5)   : {[(p.get('name'), p.get('sent_count')) for p in top5]}")

    # 3. Sorted list slice: longest threads O(1)
    long3 = g.get_longest_threads(limit=3)
    print(f"get_longest_threads  : {[(t.get('id'), t.get('size')) for t in long3]}")

    # 4. Sorted list + bisect: date range O(log n + k)
    jan_ids = g.get_emails_in_date_range("2001-01-01", "2001-01-31")
    print(f"emails Jan 2001      : {len(jan_ids)} emails")

    # 5. Inverted index: keyword posting list
    cal_ids = g.get_emails_by_keyword("california")
    print(f"keyword 'california' : {len(cal_ids)} emails")

    # 6. Inverted index: topic posting list by label (legacy)
    topic_ids = g.get_emails_by_topic("california energy crisis")
    print(f"topic energy crisis  : {len(topic_ids)} emails")

    # 7. Topic node: check email_count field is present
    all_topics = g.get_all_topics()
    print(f"total topics loaded  : {len(all_topics)}")
    if all_topics:
        sample = sorted(all_topics, key=lambda t: t.get("email_count", 0), reverse=True)[0]
        print(f"top topic            : {sample.get('topic_label')} "
              f"({sample.get('email_count', 0)} emails)")

    # 8. Thread dominant_topic: check both id and label are populated
    if long3:
        top_thread = long3[0]
        print(f"top thread topic_id  : {top_thread.get('dominant_topic_id', 'None')}")
        print(f"top thread topic_lbl : {top_thread.get('dominant_topic_label', 'None')}")

    # 9. Adjacency list: neighbors of Ken Lay
    if person:
        pid      = person["id"]
        nbrs     = g.get_neighbors(pid, direction="out")
        by_type: dict[str, int] = defaultdict(int)
        for _, _, et in nbrs:
            by_type[et] += 1
        print(f"Ken Lay out-edges    : {dict(by_type)}")

    # 10. Thread index: emails in longest thread
    if long3:
        emails_in = g.get_emails_in_thread(long3[0]["id"])
        print(f"emails in top thread : {len(emails_in)}")

    # 11. Sender index: emails sent by Ken Lay
    if person:
        sent = g.get_sent_emails(person["id"])
        print(f"Ken Lay sent emails  : {len(sent)}")

    # 12. Persons by topic (WHO_DISCUSSES pattern — label-based)
    energy_persons = g.get_persons_by_topic("california energy crisis")
    print(f"people on energy topic: {len(energy_persons)}")

    # 13. NEW: topic_id_index — get topic node by stable ID
    if all_topics:
        sample_tid = sample.get("topic_id", "")
        if sample_tid:
            node_by_id = g.get_topic_by_id(sample_tid)
            print(f"get_topic_by_id      : {node_by_id.get('topic_label') if node_by_id else 'NOT FOUND'}")

    # 14. NEW: topic-drift threads
    drift_threads = g.get_threads_with_topic_drift()
    print(f"threads with drift   : {len(drift_threads)}")

    # 15. NEW: real persons (exclude synthetic-only)
    real_pids = g.get_all_real_person_ids()
    all_pids  = list(g.type_index.get("Person", set()))
    print(f"real persons         : {len(real_pids)} / {len(all_pids)} total")

    # 16. NEW: feature vector for Ken Lay
    if person:
        fv = g.get_person_feature_vector(person["id"])
        print(f"Ken Lay feature_vec  : {fv[:4] if fv else 'None'} ... (first 4 dims)")

    # 17. NEW: comm pair edge lookup
    if person and top5:
        other = top5[0]
        if other["id"] != person["id"]:
            comm_e = g.get_comm_edge(person["id"], other["id"])
            print(f"comm_pair (Lay↔top1) : {'found' if comm_e else 'no edge'}")

    # 18. NEW: external-recipient emails
    ext_emails = g.get_emails_with_external_recipients()
    print(f"emails w/ ext recip  : {len(ext_emails)}")

    # 19. NEW: reply-tree children
    if jan_ids:
        children = g.get_children_of(jan_ids[0])
        print(f"children of jan[0]   : {len(children)} direct replies")

    # 20. Full index inventory
    s = g.stats()
    print(f"\nIndex inventory:")
    for k, v in s["indexes"].items():
        print(f"  {k:<24}: {v:>8,}")