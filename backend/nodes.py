"""
nodes.py
--------
Reads all enriched_threaded_batch_*.jsonl files (Phase-1 topic extraction)
and synthetic_parents.jsonl, then produces:

    graph_data/nodes_person.jsonl
    graph_data/nodes_email.jsonl
    graph_data/nodes_thread.jsonl
    graph_data/nodes_topic.jsonl       ← canonical topics (canon_* IDs)
    graph_data/nodes_topic_raw.jsonl   ← raw LLM topics (pre-canonicalisation fallback)
    graph_data/nodes_org.jsonl         ← one Org node per distinct domain (Change 1)
    graph_data/nodes_keyword.jsonl     ← one Keyword node per distinct rule keyword (Change 1)

Pipeline awareness
------------------
Phase 1 (topic_extraction.py) writes these fields on every record:
    extracted_topics          list[topic]
    primary_topic             topic | null
    secondary_topics          list[topic]
    topic_count               int
    low_information_email     bool
    llm_enrichment            {topics, primary_topic, secondary_topics,
                               low_information_email, _enrichment_error, enriched_by}

Phase 2 (pass2_canonical_grouping.py) ADDS (if run):
    canonical_topics          list[canonical_topic]
    primary_canonical_topic   canonical_topic | null
    secondary_canonical_topics list[canonical_topic]
    canonical_topic_count     int
    canonical_grouping        {same fields}

Each canonical_topic carries:
    canonical_topic_id        "canon_NNNNN_slug"
    canonical_topic_label     str
    canonical_topic_phrase    str
    cluster_id                int
    cluster_probability       float
    cluster_size              int
    source_topic_rank         int
    source_topic_label        str
    source_confidence         float

Threading (enron_thread_grouping.py) adds:
    thread_id, thread_root_id, parent_email_id, thread_depth,
    thread_size, thread_method, is_broadcast, is_synthetic

Synthetic parent records (synthetic_parents.jsonl) have is_synthetic=True.

Node schema changes vs previous version
----------------------------------------
Topic nodes: now use canonical_topic_id as primary key when available;
             fall back to raw topic_id if Phase 2 has not been run.
             New fields: topic_phrase, cluster_id, cluster_size, avg_confidence.

Thread nodes: NEW field topic_drift (bool) — True when emails at depth 0-2
              and emails at depth 3+ have different dominant canonical topics.
              Required by Q24 (LSH topic-drift query).

Person nodes: NEW field feature_vector (list[float], 24-dim) required by
              Annoy/VP-Tree queries Q25-Q30:
                [0]  sent_count_norm
                [1]  received_count_norm
                [2]  degree_norm          (number of distinct contacts)
                [3]  is_internal          (0.0 or 1.0)
                [4..23]  topic affinity dims (top-20 canonical topics by corpus frequency)
              The topic affinity dims are filled in a post-pass once all
              topic email_counts are known. Normalisation uses log1p + max-scale
              so high-volume senders don't dominate low-activity axes.

Email nodes: topic fields now prefer canonical_topic_* when available.
             NEW field canonical_topic_id / canonical_topic_label for direct lookup.
             Retains raw topic_id / topic_label as fallback.
             NEW fields (Change 2): has_external_recipient, has_internal_recipient,
             external_recipient_count, internal_recipient_count — computed from
             recipients + cc + bcc at write time so downstream filters avoid
             repeated edge scans.

Org nodes (Change 1): one node per distinct email domain seen across all records.
             id = "org_{domain}", type = "Org", domain = str, is_internal = bool,
             person_count = int (filled in post-pass).

Keyword nodes (Change 1): one node per distinct rule_keyword seen across all records.
             id = "kw_{keyword}", type = "Keyword", keyword = str,
             email_count = int (filled in post-pass).
"""

import json
import glob
import os
import math
from collections import defaultdict, Counter
from datetime import datetime

# ── configuration ─────────────────────────────────────────────────────────────
BATCH_DIR      = r""          # folder containing enriched_threaded_batch_*.jsonl
SYNTHETIC_PATH = r"synthetic_parents.jsonl"          # path to synthetic_parents.jsonl (set to "" to skip)
OUT_DIR        = "graph_data"
ENRON_DOMAIN   = "enron.com"

# Number of topic affinity dimensions in Person feature vectors.
# Must be ≥ 1.  Set to 20 to match the Annoy query spec (Q25-Q30).
TOPIC_AFFINITY_DIMS = 20

os.makedirs(OUT_DIR, exist_ok=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def normalize_email(e):
    if not e:
        return None
    e = e.strip().lower()
    if "@" not in e or len(e) > 100:
        return None
    return e

def person_id(email):
    return f"p_{email}"

def topic_node_id(tid):
    """Canonical or raw topic_id → graph node id."""
    return f"topic_{tid}"

def update_time_range(addr, ts, first_seen, last_seen):
    if not ts:
        return
    if addr not in first_seen or ts < first_seen[addr]:
        first_seen[addr] = ts
    if addr not in last_seen or ts > last_seen[addr]:
        last_seen[addr] = ts

def best_name(name_list):
    candidates = [n.strip() for n in name_list if n and n.strip()]
    return max(candidates, key=len) if candidates else ""

def log1p_scale(value, scale):
    """log1p normalisation: log1p(value) / log1p(scale) clamped to [0,1]."""
    if scale <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(scale))

# ── primary topic helpers — prefers canonical when available ──────────────────

def get_primary_topic(record):
    """
    Return (topic_id, topic_label, topic_phrase, topic_keywords, is_canonical)
    preferring Phase-2 canonical fields when present.
    """
    # Phase-2 canonical
    pct = record.get("primary_canonical_topic")
    if pct:
        tid   = pct.get("canonical_topic_id", "")
        label = pct.get("canonical_topic_label", "")
        phrase = pct.get("canonical_topic_phrase", "")
        kws   = []   # canonical topics don't carry per-email keywords directly
        if tid and tid not in ("canon_noise", "") and label:
            return tid, label, phrase, kws, True

    # Phase-1 raw
    enrichment = record.get("llm_enrichment") or {}
    has_error  = enrichment.get("_enrichment_error", True)
    if not has_error:
        pt = enrichment.get("primary_topic") or {}
        tid   = pt.get("topic_id", "")
        label = pt.get("topic_label", "")
        phrase = pt.get("topic_phrase", "") or ""
        kws   = pt.get("topic_keywords", [])
        if tid and tid not in ("unknown", "") and label and label != "Unknown":
            return tid, label, phrase, kws, False

    return None, None, "", [], False


def get_all_topics(record):
    """
    Return list of (topic_id, topic_label, topic_phrase, topic_keywords, is_primary, is_canonical).
    Canonical topics are preferred; raw topics used as fallback.

    FIX Problem 3: canonical cluster entries don't carry per-email keywords.
    We bridge this by building a raw-label → keywords map from llm_enrichment
    and matching against each canonical entry's source_topic_label.
    """
    results = []

    # Build raw-label → keywords lookup first (used for keyword bridging below)
    raw_kw_by_label = {}
    enrichment_outer = record.get("llm_enrichment") or {}
    if not enrichment_outer.get("_enrichment_error", True):
        pt_raw = enrichment_outer.get("primary_topic") or {}
        pt_lbl_raw = pt_raw.get("topic_label", "")
        pt_kws_raw = pt_raw.get("topic_keywords", [])
        if pt_lbl_raw and pt_kws_raw:
            raw_kw_by_label[pt_lbl_raw.lower()] = pt_kws_raw
        for sec_raw in (enrichment_outer.get("secondary_topics") or []):
            sl_raw = sec_raw.get("topic_label", "")
            sk_raw = sec_raw.get("topic_keywords", [])
            if sl_raw and sk_raw:
                raw_kw_by_label[sl_raw.lower()] = sk_raw

    canon_topics = record.get("canonical_topics") or []
    if canon_topics:
        for i, ct in enumerate(canon_topics):
            tid    = ct.get("canonical_topic_id", "")
            label  = ct.get("canonical_topic_label", "")
            phrase = ct.get("canonical_topic_phrase", "") or ""
            # FIX Problem 3: recover keywords via source_topic_label bridge
            src_lbl = ct.get("source_topic_label", "")
            kws = (
                raw_kw_by_label.get(src_lbl.lower(), [])
                or raw_kw_by_label.get(label.lower(), [])
            )
            if tid and tid not in ("canon_noise", "") and label:
                results.append((tid, label, phrase, kws, i == 0, True))
        if results:
            return results

    # Fall back to raw llm_enrichment
    enrichment = record.get("llm_enrichment") or {}
    if not enrichment.get("_enrichment_error", True):
        primary = enrichment.get("primary_topic") or {}
        pt_id   = primary.get("topic_id", "")
        pt_lbl  = primary.get("topic_label", "")
        pt_phr  = primary.get("topic_phrase", "") or ""
        pt_kws  = primary.get("topic_keywords", [])
        if pt_id and pt_id not in ("unknown", "") and pt_lbl and pt_lbl != "Unknown":
            results.append((pt_id, pt_lbl, pt_phr, pt_kws, True, False))

        for sec in (enrichment.get("secondary_topics") or []):
            sec_id  = sec.get("topic_id", "")
            sec_lbl = sec.get("topic_label", "")
            sec_phr = sec.get("topic_phrase", "") or ""
            sec_kws = sec.get("topic_keywords", [])
            if sec_id and sec_id not in ("unknown", "") and sec_lbl and sec_lbl != "Unknown":
                results.append((sec_id, sec_lbl, sec_phr, sec_kws, False, False))

    return results


# ── accumulators ──────────────────────────────────────────────────────────────
persons          = {}
emails           = {}
threads_data     = {}   # thread_id → thread node dict (built in post-pass)
topics           = {}   # topic_id  → topic node dict

# Change 1: Org and Keyword node accumulators
org_nodes        = {}   # domain → {id, type, domain, is_internal, person_count}
keyword_nodes    = {}   # keyword → {id, type, keyword, email_count}
org_persons      = defaultdict(set)    # domain → set of person emails
keyword_email_ct = defaultdict(int)    # keyword → email count

sent_counts      = defaultdict(int)
recv_counts      = defaultdict(int)
first_seen       = {}
last_seen        = {}
contact_weights  = defaultdict(lambda: defaultdict(int))
person_names     = defaultdict(list)
# FIX Problem 6: track persons touched by at least one real (non-synthetic) email
persons_with_real_email = set()

# thread accumulators
thread_email_ids    = defaultdict(list)
thread_subjects     = defaultdict(list)
thread_timestamps   = defaultdict(list)
thread_senders      = defaultdict(set)
thread_root_ids     = {}
thread_methods      = {}
thread_depths       = defaultdict(int)
thread_has_external = defaultdict(bool)
# FIX Problem 4: count by topic_id (stable), keep a label lookup separately
thread_topic_counts    = defaultdict(Counter)   # thread_id → Counter(topic_id)
thread_topic_id_to_lbl = defaultdict(dict)      # thread_id → {topic_id: label}

# topic drift: track (topic_id, is_shallow) per thread email
# shallow = thread_depth in {0,1,2}; deep = thread_depth >= 3
thread_shallow_topics = defaultdict(Counter)  # thread_id → Counter(topic_id)
thread_deep_topics    = defaultdict(Counter)  # thread_id → Counter(topic_id)

# topic accumulators
topic_email_count    = defaultdict(int)                  # topic_id → email count
topic_cluster_meta   = {}                                # topic_id → {cluster_id, cluster_size, avg_conf}
topic_keywords_seen  = defaultdict(set)                  # topic_id → set of keywords
topic_phrases_seen   = defaultdict(set)                  # topic_id → set of phrases

# person-topic interest: person_email → {topic_id → count}
# (used to build feature vectors)
person_topic_counts = defaultdict(lambda: defaultdict(int))

# ── ensure helpers ────────────────────────────────────────────────────────────

def ensure_person(email, name, domain):
    email = normalize_email(email)
    if not email:
        return
    if email not in persons:
        persons[email] = {
            "id":           person_id(email),
            "type":         "Person",
            "email":        email,
            "name":         "",
            "domain":       domain or email.split("@")[-1],
            "is_internal":  False,
            # Filled in post-pass:
            "sent_count":      0,
            "received_count":  0,
            "degree":          0,
            "first_seen":      "",
            "last_seen":       "",
            "top_contacts":    [],
            "synthetic_only":  False,   # FIX Problem 6: True if only seen in synthetic emails
            "feature_vector":  [],   # 24-dim, filled in final post-pass
        }
    if name and name.strip():
        person_names[email].append(name.strip())


def ensure_topic(topic_id, topic_label, topic_phrase, topic_keywords,
                 is_canonical, cluster_id=None, cluster_size=None, confidence=None):
    """Register or merge a topic node."""
    if not topic_id or not topic_label:
        return
    if topic_id not in topics:
        topics[topic_id] = {
            "id":            topic_node_id(topic_id),
            "type":          "Topic",
            "topic_id":      topic_id,
            "topic_label":   topic_label,
            "topic_phrase":  topic_phrase or "",
            "topic_keywords": list(topic_keywords) if topic_keywords else [],
            "is_canonical":  is_canonical,
            "cluster_id":    cluster_id,
            "cluster_size":  cluster_size,
            "email_count":   0,   # filled in post-pass
        }
    else:
        # merge keywords and phrases seen for this topic
        existing_kws = set(topics[topic_id]["topic_keywords"])
        for kw in (topic_keywords or []):
            if kw and kw not in existing_kws:
                topics[topic_id]["topic_keywords"].append(kw)
                existing_kws.add(kw)
        # keep best phrase (non-empty, longer preferred)
        if topic_phrase and len(topic_phrase) > len(topics[topic_id].get("topic_phrase", "")):
            topics[topic_id]["topic_phrase"] = topic_phrase
        # upgrade to canonical if we now have canonical data
        if is_canonical:
            topics[topic_id]["is_canonical"] = True
        if cluster_id is not None:
            topics[topic_id]["cluster_id"] = cluster_id
        if cluster_size is not None:
            topics[topic_id]["cluster_size"] = cluster_size

    # track cluster confidence for averaging
    if confidence is not None:
        topic_cluster_meta.setdefault(topic_id, {"conf_sum": 0.0, "conf_count": 0})
        topic_cluster_meta[topic_id]["conf_sum"]   += confidence
        topic_cluster_meta[topic_id]["conf_count"] += 1

def ensure_org(domain):
    """Register or no-op an Org node for the given domain."""
    if not domain:
        return
    if domain not in org_nodes:
        org_nodes[domain] = {
            "id":          f"org_{domain}",
            "type":        "Org",
            "domain":      domain,
            "is_internal": domain == ENRON_DOMAIN,
            "person_count": 0,   # filled in post-pass
        }


def ensure_keyword(kw):
    """Register or no-op a Keyword node for the given keyword string."""
    if not kw:
        return
    kw = kw.strip().lower()
    if not kw:
        return
    if kw not in keyword_nodes:
        keyword_nodes[kw] = {
            "id":          f"kw_{kw}",
            "type":        "Keyword",
            "keyword":     kw,
            "email_count": 0,   # filled in post-pass
        }




def iter_records(batch_dir, synthetic_path):
    """Yield (record, is_synthetic) for every email record."""
    batch_files = sorted(glob.glob(os.path.join(batch_dir, "threaded_batch_*.jsonl")))
    print(f"Found {len(batch_files)} batch file(s)")
    for bp in batch_files:
        print(f"  Processing {os.path.basename(bp)} ...")
        with open(bp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line), False
                    except json.JSONDecodeError:
                        continue

    if synthetic_path and os.path.exists(synthetic_path):
        print(f"  Processing synthetic_parents ...")
        with open(synthetic_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line), True
                    except json.JSONDecodeError:
                        continue


print("\n[Pass 1] Processing records ...")

for r, is_synthetic in iter_records(BATCH_DIR, SYNTHETIC_PATH):

    eid          = r.get("email_id")
    from_email   = normalize_email(r.get("from_email", ""))
    from_name    = r.get("from_name", "")
    from_domain  = r.get("from_domain", "") or (from_email.split("@")[-1] if from_email else "")
    to_emails    = [e for e in (normalize_email(x) for x in r.get("to_emails", [])) if e]
    to_names     = r.get("to_names", [])
    cc_emails    = [e for e in (normalize_email(x) for x in r.get("cc_emails", [])) if e]
    bcc_emails   = [e for e in (normalize_email(x) for x in r.get("bcc_emails", [])) if e]
    ts           = r.get("date_parsed", "")
    thread_id    = r.get("thread_id", "")
    thread_root  = r.get("thread_root_id", "")
    thread_depth = r.get("thread_depth") or 0
    is_internal  = r.get("is_internal_only", True)

    if not eid:
        continue

    # ── 1. Person nodes ───────────────────────────────────────────────────────
    # Synthetic parents may have no real recipients — still create the node.
    if from_email:
        ensure_person(from_email, from_name, from_domain)
        sent_counts[from_email] += 1
        update_time_range(from_email, ts, first_seen, last_seen)
        if not is_synthetic:
            persons_with_real_email.add(from_email)
        # Change 1: Org node for sender's domain
        if from_domain:
            ensure_org(from_domain)
            org_persons[from_domain].add(from_email)

    for i, addr in enumerate(to_emails):
        name   = to_names[i] if i < len(to_names) else ""
        domain = addr.split("@")[-1]
        ensure_person(addr, name, domain)
        recv_counts[addr] += 1
        update_time_range(addr, ts, first_seen, last_seen)
        if not is_synthetic:
            persons_with_real_email.add(addr)
        if from_email and addr != from_email:
            contact_weights[from_email][addr] += 1
            contact_weights[addr][from_email] += 1
        # Change 1: Org node for recipient's domain
        ensure_org(domain)
        org_persons[domain].add(addr)

    for addr in cc_emails + bcc_emails:
        domain = addr.split("@")[-1]
        ensure_person(addr, "", domain)
        recv_counts[addr] += 1
        update_time_range(addr, ts, first_seen, last_seen)  # FIX Problem 7: was missing for CC/BCC
        if not is_synthetic:
            persons_with_real_email.add(addr)
        if from_email and addr != from_email:
            contact_weights[from_email][addr] += 1
            contact_weights[addr][from_email] += 1
        # Change 1: Org node for CC/BCC recipient's domain
        ensure_org(domain)
        org_persons[domain].add(addr)

    # ── 2. Topic extraction (canonical preferred) ─────────────────────────────
    all_topics   = get_all_topics(r)       # list of (id, label, phrase, kws, is_primary, is_canon)
    primary_tid, primary_lbl, primary_phr, primary_kws, is_canon_primary = get_primary_topic(r)

    for (tid, label, phrase, kws, is_prim, is_can) in all_topics:
        # canonical cluster metadata
        cl_id   = None
        cl_size = None
        cl_conf = None
        if is_can:
            ct_list = r.get("canonical_topics") or []
            for ct in ct_list:
                if ct.get("canonical_topic_id") == tid:
                    cl_id   = ct.get("cluster_id")
                    cl_size = ct.get("cluster_size")
                    cl_conf = ct.get("source_confidence")
                    break
        ensure_topic(tid, label, phrase, kws, is_can, cl_id, cl_size, cl_conf)

        if is_prim:
            topic_email_count[tid] += 1

    # ── 3. Email node ─────────────────────────────────────────────────────────
    if eid not in emails:
        # Build stable topic fields — canonical preferred
        email_topic_id    = None
        email_topic_label = None
        email_topic_phr   = ""
        email_topic_kws   = []
        email_topic_enr   = False
        canon_topic_id    = None
        canon_topic_lbl   = None

        if primary_tid:
            email_topic_id    = primary_tid
            email_topic_label = primary_lbl
            email_topic_phr   = primary_phr
            email_topic_kws   = primary_kws
            email_topic_enr   = True
            if is_canon_primary:
                canon_topic_id  = primary_tid
                canon_topic_lbl = primary_lbl

        # FIX: collect ALL non-noise canonical topic_ids from every topic slot
        # (primary AND secondary).  canonical_topic_id only captures the primary;
        # canonical_topic_ids captures the full set so LSH can index every topic
        # dimension this email belongs to — including cases where the primary is
        # noise or belongs to a different cluster.
        canon_topic_ids: list[str] = []
        seen_canon: set[str] = set()
        for (tid_, _lbl_, _phr_, _kws_, _prim_, is_can_) in all_topics:
            if is_can_ and tid_ and tid_ not in seen_canon:
                canon_topic_ids.append(tid_)
                seen_canon.add(tid_)

        # Change 2: pre-compute recipient-type summary fields on Email node
        all_recip_addrs   = to_emails + cc_emails + bcc_emails
        ext_count         = sum(1 for a in all_recip_addrs if a.split("@")[-1] != ENRON_DOMAIN)
        int_count         = sum(1 for a in all_recip_addrs if a.split("@")[-1] == ENRON_DOMAIN)

        emails[eid] = {
            "id":                eid,
            "type":              "Email",
            "is_synthetic":      is_synthetic,
            "subject":           r.get("subject_normalized") or r.get("subject_raw", ""),
            "body_snippet":      r.get("body_snippet", "") or r.get("body_main_only", "")[:200],
            "timestamp":         ts,
            "sender":            from_email,
            "recipients":        to_emails,
            "cc":                cc_emails,
            "bcc":               bcc_emails,
            "thread_id":         thread_id,
            "thread_depth":      thread_depth,
            "thread_root_id":    thread_root,
            "parent_id":         r.get("parent_email_id"),
            "is_reply":          r.get("has_re_prefix", False),
            "is_forward":        r.get("has_fw_prefix", False),
            "recipient_count":   r.get("recipient_count", 0),
            "is_internal":       is_internal,
            "keywords":          r.get("rule_keywords", []),
            "entities":          r.get("rule_entities", []),
            "message_id":        r.get("message_id"),
            "in_reply_to":       r.get("in_reply_to"),
            "references":        r.get("references", []),
            # Change 2: recipient-type summary fields (avoids repeated edge scans downstream)
            "has_external_recipient":   ext_count > 0,
            "has_internal_recipient":   int_count > 0,
            "external_recipient_count": ext_count,
            "internal_recipient_count": int_count,
            # Raw topic fields (Phase 1) — always present when enriched
            "topic_id":          email_topic_id,
            "topic_label":       email_topic_label,
            "topic_phrase":      email_topic_phr,
            "topic_keywords":    email_topic_kws,
            "topic_enriched":    email_topic_enr,
            # Canonical topic fields (Phase 2) — present when pass2 has run
            # canonical_topic_id  : primary canonical only (unchanged for backwards compat)
            # canonical_topic_ids : ALL canonical topic_ids for this email (primary + secondary)
            #   Used by LSH._build() to index the email under every topic cluster it belongs to.
            "canonical_topic_id":    canon_topic_id,
            "canonical_topic_label": canon_topic_lbl,
            "canonical_topic_ids":   canon_topic_ids,
        }

    # Change 1: Keyword nodes — register every rule_keyword seen in this email
    rule_keywords = r.get("rule_keywords", [])
    for kw in rule_keywords:
        kw_norm = kw.strip().lower() if kw else ""
        if kw_norm:
            ensure_keyword(kw_norm)
            keyword_email_ct[kw_norm] += 1

    # ── 4. Thread accumulators ────────────────────────────────────────────────
    if thread_id:
        thread_email_ids[thread_id].append(eid)
        thread_timestamps[thread_id].append(ts)
        thread_senders[thread_id].add(from_email)
        for addr in to_emails + cc_emails:
            if addr:
                thread_senders[thread_id].add(addr)
        thread_root_ids[thread_id] = thread_root
        thread_methods[thread_id]  = r.get("thread_method", "")
        thread_depths[thread_id]   = max(thread_depths[thread_id], thread_depth or 0)

        if not is_internal:
            thread_has_external[thread_id] = True

        subj = r.get("subject_normalized", "")
        if thread_depth == 0:
            thread_subjects[thread_id].insert(0, subj)
        else:
            thread_subjects[thread_id].append(subj)

        # dominant topic counter (for thread node)
        # FIX Problem 4: count by topic_id (not label) so dominant_topic_id is stable
        if primary_tid and primary_lbl:
            thread_topic_counts[thread_id][primary_tid] += 1
            thread_topic_id_to_lbl[thread_id][primary_tid] = primary_lbl

        # topic drift: bucket by shallow (depth 0-2) vs deep (depth 3+)
        if primary_tid:
            if thread_depth <= 2:
                thread_shallow_topics[thread_id][primary_tid] += 1
            else:
                thread_deep_topics[thread_id][primary_tid] += 1

    # ── 5. Person-topic interest (for feature vectors) ────────────────────────
    # FIX Problem 6 (nodes): use get_all_topics so all topic dims are populated,
    # matching the fix applied to derive_edges.py person_topic_data.
    for (tid, _lbl, _phr, _kws, is_prim, _is_can) in all_topics:
        if not tid:
            continue
        if from_email:
            person_topic_counts[from_email][tid] += 1
        for addr in to_emails + cc_emails:
            if addr:
                person_topic_counts[addr][tid] += 1


print(f"\n[Pass 1] complete.")
print(f"  Persons       : {len(persons):,}")
print(f"  Emails        : {len(emails):,}")
print(f"  Threads (ids) : {len(thread_email_ids):,}")
print(f"  Topics        : {len(topics):,}")


# ══════════════════════════════════════════════════════════════════════════════
# POST-PASS: finalise Person nodes
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Post-pass] Finalising Person nodes ...")

# We need global max values for log1p normalisation of feature vectors.
# Compute these first, then build vectors in a second sweep.
max_sent     = max(sent_counts.values(), default=1)
max_received = max(recv_counts.values(), default=1)
max_degree   = max((len(v) for v in contact_weights.values()), default=1)

# Choose the top-N canonical topics (by corpus email_count) as feature dims
# so the feature vector is stable and reproducible.
topic_ranking = sorted(
    topic_email_count.items(),
    key=lambda x: -x[1]
)
top_topic_ids = [tid for tid, _ in topic_ranking[:TOPIC_AFFINITY_DIMS]]
top_topic_idx = {tid: i for i, tid in enumerate(top_topic_ids)}

for email_addr, p in persons.items():
    p["name"]           = best_name(person_names[email_addr])
    p["is_internal"]    = p["domain"] == ENRON_DOMAIN
    p["sent_count"]     = sent_counts[email_addr]
    p["received_count"] = recv_counts[email_addr]
    p["degree"]         = len(contact_weights[email_addr])
    p["first_seen"]     = first_seen.get(email_addr, "")
    p["last_seen"]      = last_seen.get(email_addr, "")
    contacts            = sorted(contact_weights[email_addr].items(), key=lambda x: -x[1])[:5]
    p["top_contacts"]   = [{"email": addr, "weight": w} for addr, w in contacts]
    # FIX Problem 6: mark persons only ever seen in synthetic emails
    p["synthetic_only"] = email_addr not in persons_with_real_email

    # ── 24-dim feature vector ────────────────────────────────────────────────
    # Dims 0-3: behavioural scalars
    fv = [
        log1p_scale(sent_counts[email_addr],                 max_sent),
        log1p_scale(recv_counts[email_addr],                 max_received),
        log1p_scale(len(contact_weights[email_addr]),        max_degree),
        1.0 if p["domain"] == ENRON_DOMAIN else 0.0,
    ]
    # Dims 4 .. 4+TOPIC_AFFINITY_DIMS-1: topic affinity
    pt_counts = person_topic_counts[email_addr]
    max_topic_count = max(pt_counts.values(), default=1)
    topic_dims = [0.0] * TOPIC_AFFINITY_DIMS
    for tid, cnt in pt_counts.items():
        if tid in top_topic_idx:
            topic_dims[top_topic_idx[tid]] = log1p_scale(cnt, max_topic_count)
    fv.extend(topic_dims)

    # Pad to exactly 4 + TOPIC_AFFINITY_DIMS dims (in case TOPIC_AFFINITY_DIMS < 20)
    while len(fv) < 4 + TOPIC_AFFINITY_DIMS:
        fv.append(0.0)

    p["feature_vector"]  = [round(x, 5) for x in fv]
    p["topic_affinity"]  = {
        tid: round(log1p_scale(cnt, max_topic_count), 5)
        for tid, cnt in pt_counts.items()
    }


# ══════════════════════════════════════════════════════════════════════════════
# POST-PASS: finalise Topic nodes
# ══════════════════════════════════════════════════════════════════════════════
print("[Post-pass] Finalising Topic nodes ...")

for tid, node in topics.items():
    node["email_count"] = topic_email_count.get(tid, 0)
    meta = topic_cluster_meta.get(tid)
    if meta and meta["conf_count"] > 0:
        node["avg_confidence"] = round(meta["conf_sum"] / meta["conf_count"], 4)
    else:
        node["avg_confidence"] = None

# Build a secondary raw-topic file for any non-canonical topics
# (useful during development before pass2 has been run on all batches).
raw_topics = [n for n in topics.values() if not n["is_canonical"]]


# ══════════════════════════════════════════════════════════════════════════════
# POST-PASS: finalise Thread nodes
# ══════════════════════════════════════════════════════════════════════════════
print("[Post-pass] Finalising Thread nodes ...")

for tid, email_ids in thread_email_ids.items():
    timestamps = [t for t in thread_timestamps[tid] if t]
    start = min(timestamps) if timestamps else ""
    end   = max(timestamps) if timestamps else ""

    duration_days = 0
    if start and end and start != end:
        try:
            fmt      = lambda s: s.replace("Z", "+00:00")
            dt_start = datetime.fromisoformat(fmt(start))
            dt_end   = datetime.fromisoformat(fmt(end))
            duration_days = max(0, (dt_end - dt_start).days)
        except Exception:
            pass

    subject_root = thread_subjects[tid][0] if thread_subjects[tid] else ""
    participants = [e for e in thread_senders[tid] if e]

    topic_counter  = thread_topic_counts.get(tid, Counter())
    # FIX Problem 4: dominant_topic_id is the stable key; label is looked up separately
    dominant_topic_id  = topic_counter.most_common(1)[0][0] if topic_counter else None
    dominant_topic_lbl = (
        thread_topic_id_to_lbl.get(tid, {}).get(dominant_topic_id)
        if dominant_topic_id else None
    )
    topic_enriched = dominant_topic_id is not None

    # ── topic drift (Q24) ────────────────────────────────────────────────────
    # A thread has drifted if its dominant shallow topic ≠ dominant deep topic
    # AND there are deep emails (depth ≥ 3) in the thread.
    shallow_ctr = thread_shallow_topics.get(tid, Counter())
    deep_ctr    = thread_deep_topics.get(tid, Counter())

    topic_drift = False
    shallow_dom_id  = shallow_ctr.most_common(1)[0][0] if shallow_ctr else None
    deep_dom_id     = deep_ctr.most_common(1)[0][0]    if deep_ctr    else None

    if shallow_dom_id and deep_dom_id and shallow_dom_id != deep_dom_id:
        topic_drift = True

    # Resolve labels for shallow/deep dominant topics
    # FIX Problem 4: store both id and label for shallow/deep topics too
    shallow_dom_lbl = (
        thread_topic_id_to_lbl.get(tid, {}).get(shallow_dom_id)
        if shallow_dom_id else None
    )
    deep_dom_lbl = (
        thread_topic_id_to_lbl.get(tid, {}).get(deep_dom_id)
        if deep_dom_id else None
    )

    threads_data[tid] = {
        "id":                tid,
        "type":              "Thread",
        "subject_root":      subject_root,
        "start_time":        start,
        "end_time":          end,
        "size":              len(email_ids),
        "depth":             thread_depths[tid],
        "root_email_id":     thread_root_ids.get(tid, ""),
        "email_ids":         email_ids,
        "participants":      participants,
        "participant_count": len(participants),
        "method":            thread_methods.get(tid, ""),
        "has_external":      thread_has_external.get(tid, False),
        "duration_days":     duration_days,
        # FIX Problem 4: expose both id and label for dominant/shallow/deep topics
        "dominant_topic_id":    dominant_topic_id,
        "dominant_topic_label": dominant_topic_lbl,
        # keep legacy "dominant_topic" pointing to the label for backwards compat
        "dominant_topic":       dominant_topic_lbl,
        "topic_enriched":       topic_enriched,
        # Q24 — topic drift
        "topic_drift":          topic_drift,
        "shallow_topic_id":     shallow_dom_id,
        "shallow_topic_label":  shallow_dom_lbl,
        "shallow_topic":        shallow_dom_id,    # legacy: kept as id (was id before)
        "deep_topic_id":        deep_dom_id,
        "deep_topic_label":     deep_dom_lbl,
        "deep_topic":           deep_dom_id,       # legacy: kept as id (was id before)
    }


# ══════════════════════════════════════════════════════════════════════════════
# POST-PASS: finalise Org and Keyword nodes (Change 1)
# ══════════════════════════════════════════════════════════════════════════════
print("[Post-pass] Finalising Org and Keyword nodes ...")

for domain, node in org_nodes.items():
    node["person_count"] = len(org_persons[domain])

for kw, node in keyword_nodes.items():
    node["email_count"] = keyword_email_ct[kw]


# ══════════════════════════════════════════════════════════════════════════════
# WRITE OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(records):,} → {os.path.basename(path)}")


print("\n[Write] Writing node files ...")

# FIX Problem 5: nodes_topic.jsonl = canonical only (matches stated contract in header).
# nodes_topic_raw.jsonl = non-canonical raw topics only.
# If pass2 has not been run (no canonical topics at all), fall back to writing
# all topics to nodes_topic.jsonl so the file is never empty.
canon_topics     = [n for n in topics.values() if n["is_canonical"]]
raw_topics_write = [n for n in topics.values() if not n["is_canonical"]]
all_topics       = list(topics.values())
topic_main_file  = canon_topics if canon_topics else all_topics  # fallback when pass2 not run

write_jsonl(os.path.join(OUT_DIR, "nodes_person.jsonl"), list(persons.values()))
write_jsonl(os.path.join(OUT_DIR, "nodes_email.jsonl"),  list(emails.values()))
write_jsonl(os.path.join(OUT_DIR, "nodes_thread.jsonl"), list(threads_data.values()))
write_jsonl(os.path.join(OUT_DIR, "nodes_topic.jsonl"),  topic_main_file)      # canonical only (or all if no canon)
write_jsonl(os.path.join(OUT_DIR, "nodes_topic_raw.jsonl"), raw_topics_write)  # raw only
# Change 1: Org and Keyword node files
write_jsonl(os.path.join(OUT_DIR, "nodes_org.jsonl"),     list(org_nodes.values()))
write_jsonl(os.path.join(OUT_DIR, "nodes_keyword.jsonl"), list(keyword_nodes.values()))

print(f"\nSummary:")
print(f"  Person nodes  : {len(persons):,}")
print(f"  Email nodes   : {len(emails):,}")
print(f"  Thread nodes  : {len(threads_data):,}")
print(f"  Topic nodes   : {len(all_topics):,}  (canonical: {len(canon_topics):,}, raw: {len(raw_topics_write):,})")
print(f"  Org nodes     : {len(org_nodes):,}")
print(f"  Keyword nodes : {len(keyword_nodes):,}")
print(f"  Feature vector dims: {4 + TOPIC_AFFINITY_DIMS}  (4 scalar + {TOPIC_AFFINITY_DIMS} topic affinity)")
print(f"  Threads with topic_drift=True: {sum(1 for t in threads_data.values() if t['topic_drift']):,}")
print("Done.")
