"""
derive_edges.py
---------------
Two-pass script producing all graph edge files.

Pipeline awareness
------------------
Phase 1 (topic_extraction.py) exposes:
    extracted_topics, primary_topic, secondary_topics,
    topic_count, low_information_email, llm_enrichment

Phase 2 (pass2_canonical_grouping.py) adds:
    canonical_topics, primary_canonical_topic,
    canonical_grouping, canonical_topic_count

Threading (enron_thread_grouping.py) adds:
    thread_id, thread_root_id, parent_email_id, thread_depth,
    thread_size, thread_method, is_broadcast, is_synthetic

Synthetic parents (synthetic_parents.jsonl): is_synthetic=True records with
minimal person data.  They participate in SENT, REPLIED_TO, SAME_THREAD edges
but have no TO/CC/keyword/topic edges (no recipient list is stored).

Edge files produced in graph_data/
------------------------------------
    edges_sent.jsonl
    edges_to.jsonl
    edges_cc.jsonl
    edges_bcc.jsonl                      — Change 3: emitted when BCC recipients present
    edges_replied_to.jsonl
    edges_same_thread.jsonl
    edges_communicates_with.jsonl
    edges_works_with.jsonl
    edges_forwarded_to.jsonl
    edges_same_domain.jsonl
    edges_keyword_mention.jsonl
    edges_discusses_topic.jsonl          — canonical topic_id preferred
    edges_person_interest_topic.jsonl    — canonical topic_id preferred

Changes vs previous version
-----------------------------
1. canonical_topic_id used on DISCUSSES_TOPIC and PERSON_INTEREST_TOPIC edges
   when Phase-2 has run; raw topic_id used as fallback.
2. Synthetic parent records are included in SENT and SAME_THREAD passes so
   the thread graph is complete (synthetic nodes are Email nodes in the graph).
3. COMMUNICATES_WITH gets a new `topic_overlap` field — sorted list of
   canonical_topic_ids that both persons were involved in — needed by Q17/Q18
   (cluster intersection queries) and Q15 (email-between-people-by-topic).
4. PERSON_INTEREST_TOPIC gains `canonical_topic_id` field and `keywords` list
   from the canonical topic metadata, used by Q22 (WHO_DISCUSSES) and Q28
   (TOP_SPECIALISTS).
5. Pass 1 now also indexes all canonical topic mentions per person-pair so
   COMMUNICATES_WITH topic_overlap can be populated efficiently.
6. Change 3: edges_bcc.jsonl is now emitted for any record that has BCC
   recipients, using the same schema pattern as CC edges.  The file is only
   written when at least one BCC edge exists; otherwise it is omitted.
"""

import json
import glob
import os
from collections import defaultdict, Counter
from datetime import datetime, timezone

BATCH_DIR      = r""    # folder with enriched_threaded_batch_*.jsonl
SYNTHETIC_PATH = r"synthetic_parents.jsonl"    # path to synthetic_parents.jsonl (set "" to skip)
OUT_DIR        = "graph_data"
ENRON_DOMAIN   = "enron.com"
MIN_WORKS_WITH = 10     # minimum total email exchanges for a WORKS_WITH edge

os.makedirs(OUT_DIR, exist_ok=True)

STOPWORDS = {
    "the","and","for","are","but","not","you","all","can","had","her","was",
    "one","our","out","get","has","him","his","how","its","let","may","now",
    "old","see","two","way","who","did","new","few","any","she","too","use",
    "been","have","that","this","they","from","your","with","will","more",
    "also","just","like","over","such","than","then","them","well","were",
    "what","when","into","some","said","each","make","time","very","even",
    "back","only","come","could","would","should","there","their","about",
    "after","before","these","those","where","which","while","being","going",
    "having","during","since","until","today","tomorrow","please","thanks",
    "thank","hello","dear","best","regards","sincerely","attached","email",
    "mail","message","sent","subject","date","meeting","call","talk","speak",
    "know","think","need","want","look","good","work","great","right","going",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def normalize_email(e):
    if not e:
        return None
    e = e.strip().lower()
    if "@" not in e or len(e) > 100:
        return None
    return e

def person_id(e):
    return f"p_{e}"

def topic_node_id(topic_id):
    return f"topic_{topic_id}"

def comm_key(a, b):
    return (a, b) if a < b else (b, a)

from datetime import datetime, timezone

def parse_ts(ts_str):
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        
        # FIX: make all datetimes timezone-aware
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
            
        return dt
    except Exception:
        return None

def format_delay(seconds):
    if seconds is None or seconds < 0:
        return None
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{m}m {s}s"
    elif seconds < 86400:
        h, rem = divmod(seconds, 3600)
        m = rem // 60
        return f"{h}h {m}m"
    else:
        d, rem = divmod(seconds, 86400)
        h = rem // 3600
        return f"{d}d {h}h"

def month_str(ts_str):
    dt = parse_ts(ts_str)
    return dt.strftime("%Y-%m") if dt else None

def reciprocity_label(ratio):
    if ratio >= 0.7:
        return "high"
    elif ratio >= 0.4:
        return "medium"
    return "low"

def collab_score(weight, shared_threads):
    return round(min(weight / 100.0, 1.0) * 0.7 + min(shared_threads / 20.0, 1.0) * 0.3, 3)

edge_counts = defaultdict(int)
def next_id(prefix):
    edge_counts[prefix] += 1
    return f"{prefix}_{edge_counts[prefix]:08d}"


# ── topic resolution helpers ──────────────────────────────────────────────────

def get_primary_topic(record):
    """
    Return (topic_id, topic_label, topic_keywords, is_canonical).
    Prefers Phase-2 canonical; falls back to Phase-1 raw.
    """
    pct = record.get("primary_canonical_topic")
    if pct:
        tid   = pct.get("canonical_topic_id", "")
        label = pct.get("canonical_topic_label", "")
        if tid and tid not in ("canon_noise", "") and label:
            return tid, label, [], True

    enrichment = record.get("llm_enrichment") or {}
    if not enrichment.get("_enrichment_error", True):
        pt    = enrichment.get("primary_topic") or {}
        tid   = pt.get("topic_id", "")
        label = pt.get("topic_label", "")
        kws   = pt.get("topic_keywords", [])
        if tid and tid not in ("unknown", "") and label and label != "Unknown":
            return tid, label, kws, False

    return None, None, [], False


def get_all_topics(record):
    """
    Return list of (topic_id, topic_label, topic_keywords, is_primary, is_canonical).
    Canonical preferred; raw fallback.

    FIX Problem 3: canonical topic entries carry kws=[] because the canonical
    cluster metadata doesn't store per-email keywords.  We bridge this gap by
    building a raw-label → keywords map from llm_enrichment and then looking up
    the canonical entry's source_topic_label.  If a match is found the raw
    keywords are attached to the canonical entry so edges carry useful keyword
    data.
    """
    results = []

    # Build a raw-label → keywords lookup from this record's llm_enrichment.
    raw_kw_by_label = {}
    enrichment = record.get("llm_enrichment") or {}
    if not enrichment.get("_enrichment_error", True):
        pt = enrichment.get("primary_topic") or {}
        pt_lbl = pt.get("topic_label", "")
        pt_kws = pt.get("topic_keywords", [])
        if pt_lbl and pt_kws:
            raw_kw_by_label[pt_lbl.lower()] = pt_kws
        for sec in (enrichment.get("secondary_topics") or []):
            sl = sec.get("topic_label", "")
            sk = sec.get("topic_keywords", [])
            if sl and sk:
                raw_kw_by_label[sl.lower()] = sk

    canon_topics = record.get("canonical_topics") or []
    if canon_topics:
        for i, ct in enumerate(canon_topics):
            tid   = ct.get("canonical_topic_id", "")
            label = ct.get("canonical_topic_label", "")
            # FIX Problem 3: try to recover keywords via source_topic_label bridge
            src_lbl = ct.get("source_topic_label", "")
            kws = (
                raw_kw_by_label.get(src_lbl.lower(), [])
                or raw_kw_by_label.get(label.lower(), [])
            )
            if tid and tid not in ("canon_noise", "") and label:
                results.append((tid, label, kws, i == 0, True))
        if results:
            return results

    if not enrichment.get("_enrichment_error", True):
        pt  = enrichment.get("primary_topic") or {}
        tid = pt.get("topic_id", "")
        lbl = pt.get("topic_label", "")
        kws = pt.get("topic_keywords", [])
        if tid and tid not in ("unknown", "") and lbl and lbl != "Unknown":
            results.append((tid, lbl, kws, True, False))
        for sec in (enrichment.get("secondary_topics") or []):
            st  = sec.get("topic_id", "")
            sl  = sec.get("topic_label", "")
            sk  = sec.get("topic_keywords", [])
            if st and st not in ("unknown", "") and sl and sl != "Unknown":
                results.append((st, sl, sk, False, False))

    return results


# ── record iterator ───────────────────────────────────────────────────────────

def iter_all_records(batch_dir, synthetic_path):
    """Yield (record, is_synthetic)."""
    batch_files = sorted(glob.glob(os.path.join(batch_dir, "threaded_batch_*.jsonl")))
    print(f"Found {len(batch_files)} batch file(s)")
    for bp in batch_files:
        print(f"  {os.path.basename(bp)}")
        with open(bp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line), False
                    except json.JSONDecodeError:
                        continue

    if synthetic_path and os.path.exists(synthetic_path):
        print(f"  synthetic_parents.jsonl")
        with open(synthetic_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line), True
                    except json.JSONDecodeError:
                        continue


# ══════════════════════════════════════════════════════════════════════════════
# PASS 1 — build lookup tables
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Pass 1] Building lookup tables ...")

email_ts       = {}
email_subjects = {}

comm_data = defaultdict(lambda: {
    "a_to_b": 0, "b_to_a": 0,
    "timestamps": [], "months": [],
})

person_threads = defaultdict(set)

# Per-person topic counts (for PERSON_INTEREST_TOPIC and feature vectors)
# person_email → {topic_id → {"label": str, "keywords": list, "sent": int,
#                              "received": int, "months": [], "is_canonical": bool}}
person_topic_data = defaultdict(lambda: defaultdict(lambda: {
    "label": "", "keywords": [], "sent": 0, "received": 0,
    "months": [], "is_canonical": False
}))

# Per-pair topic sets (for COMMUNICATES_WITH topic_overlap field)
# comm_key(a,b) → set of canonical/raw topic_ids
pair_topics = defaultdict(set)

for r, is_synthetic in iter_all_records(BATCH_DIR, SYNTHETIC_PATH):

    eid        = r.get("email_id")
    ts         = r.get("date_parsed", "")
    from_email = normalize_email(r.get("from_email", ""))
    to_emails  = [e for e in (normalize_email(x) for x in r.get("to_emails",  [])) if e]
    cc_emails  = [e for e in (normalize_email(x) for x in r.get("cc_emails",  [])) if e]
    bcc_emails = [e for e in (normalize_email(x) for x in r.get("bcc_emails", [])) if e]
    thread_id  = r.get("thread_id", "")
    subject    = r.get("subject_normalized", "") or ""
    all_recip  = to_emails + cc_emails + bcc_emails

    if eid:
        email_ts[eid]       = ts
        email_subjects[eid] = subject

    if from_email:
        if thread_id:
            person_threads[from_email].add(thread_id)
        for addr in all_recip:
            key = comm_key(from_email, addr)
            cd  = comm_data[key]
            if from_email <= addr:
                cd["a_to_b"] += 1
            else:
                cd["b_to_a"] += 1
            if ts:
                cd["timestamps"].append(ts)
                m = month_str(ts)
                if m:
                    cd["months"].append(m)

    for addr in all_recip:
        if thread_id:
            person_threads[addr].add(thread_id)

    # Topic data for PERSON_INTEREST_TOPIC and pair_topics
    # FIX (Problems 1 & 2): use get_all_topics() so secondary topics are
    # counted for both person-topic profiles and pair topic_overlap.
    m = month_str(ts)
    for (pt_id, pt_lbl, pt_kws, is_prim, is_canon) in get_all_topics(r):
        if not pt_id:
            continue
        if from_email:
            d = person_topic_data[from_email][pt_id]
            d["label"]        = pt_lbl
            # Merge keywords: prefer non-empty; accumulate if already have some
            if pt_kws:
                existing = set(d["keywords"])
                for kw in pt_kws:
                    if kw not in existing:
                        d["keywords"].append(kw)
                        existing.add(kw)
            d["is_canonical"] = is_canon
            d["sent"]        += 1
            if m:
                d["months"].append(m)

        for addr in all_recip:
            if addr:
                d = person_topic_data[addr][pt_id]
                d["label"]        = pt_lbl
                if pt_kws:
                    existing = set(d["keywords"])
                    for kw in pt_kws:
                        if kw not in existing:
                            d["keywords"].append(kw)
                            existing.add(kw)
                d["is_canonical"] = is_canon
                d["received"]    += 1
                if m:
                    d["months"].append(m)

        # register topic for each communicating pair (for topic_overlap)
        # FIX (Problem 2): all topics (not just primary) contribute to pair set
        if from_email:
            for addr in all_recip:
                if addr and addr != from_email:
                    pair_topics[comm_key(from_email, addr)].add(pt_id)

print(f"  email_ts entries       : {len(email_ts):,}")
print(f"  comm pairs             : {len(comm_data):,}")
print(f"  persons with threads   : {len(person_threads):,}")
print(f"  persons with topic data: {len(person_topic_data):,}")

# Shared thread counts
print("  Computing shared thread counts ...")
shared_threads_cache = {}
for (a, b), cd in comm_data.items():
    if cd["a_to_b"] + cd["b_to_a"] >= 2:
        shared_threads_cache[(a, b)] = len(person_threads[a] & person_threads[b])

print(f"  Shared thread pairs    : {len(shared_threads_cache):,}")


# ══════════════════════════════════════════════════════════════════════════════
# PASS 2 — emit edge records
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Pass 2] Emitting edges ...")

sent_edges        = []
to_edges          = []
cc_edges          = []
bcc_edges         = []   # Change 3: BCC edges
replied_to_edges  = []
same_thread_edges = []
forwarded_edges   = []
keyword_edges     = []
discusses_edges   = []

domain_persons    = defaultdict(set)
seen_same_thread  = set()
seen_keyword      = set()

import re
def strip_prefix(s):
    return re.sub(r'^(re|fw|fwd)\s*:\s*', '', (s or "").strip().lower(), flags=re.I)

for r, is_synthetic in iter_all_records(BATCH_DIR, SYNTHETIC_PATH):

    eid            = r.get("email_id")
    from_email     = normalize_email(r.get("from_email", ""))
    from_domain    = r.get("from_domain", "") or (from_email.split("@")[-1] if from_email else "")
    to_emails      = [e for e in (normalize_email(x) for x in r.get("to_emails",  [])) if e]
    cc_emails      = [e for e in (normalize_email(x) for x in r.get("cc_emails",  [])) if e]
    bcc_emails     = [e for e in (normalize_email(x) for x in r.get("bcc_emails", [])) if e]  # Change 3
    ts             = r.get("date_parsed", "")
    thread_id      = r.get("thread_id", "")
    thread_depth   = r.get("thread_depth") or 0
    parent_id      = r.get("parent_email_id")
    subject        = r.get("subject_normalized", "") or ""
    is_forward     = r.get("has_fw_prefix", False)
    is_reply       = r.get("has_re_prefix", False)
    recipient_count= r.get("recipient_count", 0)
    keywords       = r.get("rule_keywords", [])
    all_recip      = to_emails + cc_emails + bcc_emails  # Change 3: include BCC in domain accumulation

    if not eid:
        continue

    # ── SENT ──────────────────────────────────────────────────────────────────
    if from_email:
        sent_edges.append({
            "id":                next_id("sent"),
            "type":              "SENT",
            "source":            person_id(from_email),
            "target":            eid,
            "timestamp":         ts,
            "is_thread_starter": thread_depth == 0,
            "is_reply":          is_reply,
            "is_forward":        is_forward,
            "recipient_count":   recipient_count,
            "thread_id":         thread_id,
            "is_synthetic":      is_synthetic,
        })

    # Synthetic parent nodes rarely have to_emails — skip recipient-level edges.
    if is_synthetic:
        # Still register domain and thread membership.
        if from_email and from_domain:
            domain_persons[from_domain].add(from_email)
        if thread_id:
            key = (eid, thread_id)
            if key not in seen_same_thread:
                seen_same_thread.add(key)
                same_thread_edges.append({
                    "id":        next_id("same_thread"),
                    "type":      "SAME_THREAD",
                    "source":    eid,
                    "target":    thread_id,
                    "depth":     thread_depth,
                    "is_root":   thread_depth == 0,
                    "timestamp": ts,
                    "is_synthetic": True,
                })
        continue

    # ── TO ────────────────────────────────────────────────────────────────────
    for addr in to_emails:
        key             = comm_key(from_email, addr) if from_email else None
        interaction_cnt = (comm_data[key]["a_to_b"] + comm_data[key]["b_to_a"]) if key else 0
        is_int          = addr.split("@")[-1] == ENRON_DOMAIN
        to_edges.append({
            "id":                next_id("to"),
            "type":              "TO",
            "source":            eid,
            "target":            person_id(addr),
            "timestamp":         ts,
            "recipient_role":    "primary",
            "is_internal":       is_int,
            "interaction_count": interaction_cnt,
            "is_frequent":       interaction_cnt >= 10,
            "is_sole_recipient": recipient_count == 1,
        })

    # ── CC ────────────────────────────────────────────────────────────────────
    for addr in cc_emails:
        key             = comm_key(from_email, addr) if from_email else None
        interaction_cnt = (comm_data[key]["a_to_b"] + comm_data[key]["b_to_a"]) if key else 0
        shared_t        = shared_threads_cache.get(key, 0) if key else 0
        is_int          = addr.split("@")[-1] == ENRON_DOMAIN
        cc_edges.append({
            "id":                  next_id("cc"),
            "type":                "CC",
            "source":              eid,
            "target":              person_id(addr),
            "timestamp":           ts,
            "recipient_role":      "secondary",
            "is_internal":         is_int,
            "interaction_count":   interaction_cnt,
            "is_frequent":         interaction_cnt >= 10,
            "shared_thread_count": shared_t,
        })

    # ── BCC (Change 3) ────────────────────────────────────────────────────────
    for addr in bcc_emails:
        key             = comm_key(from_email, addr) if from_email else None
        interaction_cnt = (comm_data[key]["a_to_b"] + comm_data[key]["b_to_a"]) if key else 0
        shared_t        = shared_threads_cache.get(key, 0) if key else 0
        is_int          = addr.split("@")[-1] == ENRON_DOMAIN
        bcc_edges.append({
            "id":                  next_id("bcc"),
            "type":                "BCC",
            "source":              eid,
            "target":              person_id(addr),
            "timestamp":           ts,
            "recipient_role":      "hidden",
            "is_internal":         is_int,
            "interaction_count":   interaction_cnt,
            "is_frequent":         interaction_cnt >= 10,
            "shared_thread_count": shared_t,
        })

    # ── REPLIED_TO ────────────────────────────────────────────────────────────
    if parent_id:
        parent_ts      = email_ts.get(parent_id)
        parent_subject = email_subjects.get(parent_id, "")
        delay_secs     = None
        delay_human    = None
        if parent_ts and ts:
            dt_r = parse_ts(ts)
            dt_p = parse_ts(parent_ts)
            if dt_r and dt_p:
                diff = (dt_r - dt_p).total_seconds()
                if diff >= 0:
                    delay_secs  = int(diff)
                    delay_human = format_delay(diff)

        subject_changed = strip_prefix(subject) != strip_prefix(parent_subject) \
                          if parent_subject else None

        replied_to_edges.append({
            "id":                  next_id("replied_to"),
            "type":                "REPLIED_TO",
            "source":              eid,
            "target":              parent_id,
            "timestamp":           ts,
            "reply_delay_seconds": delay_secs,
            "reply_delay_human":   delay_human,
            "parent_depth":        max(0, thread_depth - 1),
            "child_depth":         thread_depth,
            "subject_changed":     subject_changed,
            "thread_id":           thread_id,
        })

    # ── SAME_THREAD ───────────────────────────────────────────────────────────
    if thread_id:
        key = (eid, thread_id)
        if key not in seen_same_thread:
            seen_same_thread.add(key)
            same_thread_edges.append({
                "id":        next_id("same_thread"),
                "type":      "SAME_THREAD",
                "source":    eid,
                "target":    thread_id,
                "depth":     thread_depth,
                "is_root":   thread_depth == 0,
                "timestamp": ts,
                "is_synthetic": False,
            })

    # ── FORWARDED_TO ──────────────────────────────────────────────────────────
    if is_forward and from_email:
        qs      = r.get("quoted_subject_candidates", [])
        qf      = r.get("quoted_from_candidates", [])
        orig_s  = qs[0] if qs else None
        orig_fr = qf[0] if qf else None
        for addr in to_emails:
            is_int = addr.split("@")[-1] == ENRON_DOMAIN
            forwarded_edges.append({
                "id":               next_id("forwarded_to"),
                "type":             "FORWARDED_TO",
                "source":           eid,
                "target":           person_id(addr),
                "timestamp":        ts,
                "original_subject": orig_s,
                "original_sender":  orig_fr,
                "is_internal":      is_int,
            })

    # ── SAME_DOMAIN accumulation ──────────────────────────────────────────────
    if from_email and from_domain:
        domain_persons[from_domain].add(from_email)
    for addr in all_recip:
        d = addr.split("@")[-1]
        if d:
            domain_persons[d].add(addr)

    # ── KEYWORD_MENTION ───────────────────────────────────────────────────────
    for kw in keywords:
        kw = kw.strip().lower()
        if not kw or kw in STOPWORDS or len(kw) < 3 or kw.isdigit():
            continue
        key = (eid, kw)
        if key not in seen_keyword:
            seen_keyword.add(key)
            keyword_edges.append({
                "id":        next_id("keyword"),
                "type":      "KEYWORD_MENTION",
                "source":    eid,
                "target":    f"kw_{kw}",
                "keyword":   kw,
                "timestamp": ts,
            })

    # ── DISCUSSES_TOPIC ───────────────────────────────────────────────────────
    # Uses canonical topic_id when available, raw topic_id as fallback.
    for (tid, label, kws, is_prim, is_can) in get_all_topics(r):
        discusses_edges.append({
            "id":               next_id("discusses"),
            "type":             "DISCUSSES_TOPIC",
            "source":           eid,
            "target":           topic_node_id(tid),
            "topic_id":         tid,
            "label":            label,
            "topic_keywords":   kws,
            "is_primary":       is_prim,
            "is_canonical":     is_can,
            "timestamp":        ts,
            "is_internal":      r.get("is_internal_only", True),
        })

print("[Pass 2] complete.")


# ── post-pass: COMMUNICATES_WITH + WORKS_WITH ─────────────────────────────────
print("\nBuilding social edges ...")

communicates_edges = []
works_with_edges   = []

for (a, b), cd in comm_data.items():
    total = cd["a_to_b"] + cd["b_to_a"]
    if total == 0:
        continue

    timestamps    = sorted(cd["timestamps"])
    first_c       = timestamps[0]  if timestamps else None
    last_c        = timestamps[-1] if timestamps else None
    months        = cd["months"]
    active_months = len(set(months))
    peak_month    = max(set(months), key=months.count) if months else None
    shared_t      = shared_threads_cache.get((a, b), 0)
    topic_overlap = sorted(pair_topics.get((a, b), set()))  # NEW: shared topics

    communicates_edges.append({
        "id":                  next_id("comm"),
        "type":                "COMMUNICATES_WITH",
        "source":              person_id(a),
        "target":              person_id(b),
        "weight":              total,
        "a_to_b":              cd["a_to_b"],
        "b_to_a":              cd["b_to_a"],
        "first_contact":       first_c,
        "last_contact":        last_c,
        "active_months":       active_months,
        "peak_month":          peak_month,
        "shared_thread_count": shared_t,
        "topic_overlap":       topic_overlap,    # used by Q15, Q17, Q18
    })

    if total >= MIN_WORKS_WITH:
        a2b = cd["a_to_b"]
        b2a = cd["b_to_a"]
        mx  = max(a2b, b2a)
        recip_ratio = round(min(a2b, b2a) / mx, 3) if mx > 0 else 0.0
        works_with_edges.append({
            "id":                  next_id("works_with"),
            "type":                "WORKS_WITH",
            "source":              person_id(a),
            "target":              person_id(b),
            "weight":              total,
            "collaboration_score": collab_score(total, shared_t),
            "reciprocity":         reciprocity_label(recip_ratio),
            "reciprocity_ratio":   recip_ratio,
            "shared_thread_count": shared_t,
            "first_contact":       first_c,
            "last_contact":        last_c,
            "topic_overlap":       topic_overlap,
        })


# ── post-pass: SAME_DOMAIN ────────────────────────────────────────────────────
same_domain_edges = []
seen_sd = set()
for domain, person_emails in domain_persons.items():
    for email in person_emails:
        key = (email, domain)
        if key not in seen_sd:
            seen_sd.add(key)
            same_domain_edges.append({
                "id":          next_id("same_domain"),
                "type":        "SAME_DOMAIN",
                "source":      person_id(email),
                "target":      f"org_{domain}",
                "domain":      domain,
                "is_internal": domain == ENRON_DOMAIN,
            })


# ── post-pass: PERSON_INTEREST_TOPIC ─────────────────────────────────────────
print("Building PERSON_INTEREST_TOPIC edges ...")

person_interest_edges = []

for person_email, topic_dict in person_topic_data.items():
    ranked = sorted(
        topic_dict.items(),
        key=lambda x: x[1]["sent"] + x[1]["received"],
        reverse=True,
    )
    for rank, (pt_id, data) in enumerate(ranked, start=1):
        total  = data["sent"] + data["received"]
        months = data["months"]
        peak_m = max(set(months), key=months.count) if months else None

        person_interest_edges.append({
            "id":                next_id("interest"),
            "type":              "PERSON_INTEREST_TOPIC",
            "source":            person_id(person_email),
            "target":            topic_node_id(pt_id),
            "topic_id":          pt_id,           # canonical or raw
            "label":             data["label"],
            "keywords":          data["keywords"], # for Q22 / Q28
            "is_canonical":      data["is_canonical"],
            "weight":            total,
            "as_sender":         data["sent"],
            "as_recipient":      data["received"],
            "peak_month":        peak_m,
            "topic_rank":        rank,             # 1 = person's top topic
        })


# ── write all edge files ──────────────────────────────────────────────────────
def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  {len(records):>9,}  →  {os.path.basename(path)}")

print("\nWriting edge files ...")
write_jsonl(os.path.join(OUT_DIR, "edges_sent.jsonl"),                   sent_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_to.jsonl"),                     to_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_cc.jsonl"),                     cc_edges)
# Change 3: only write BCC file if there is actual BCC data
if bcc_edges:
    write_jsonl(os.path.join(OUT_DIR, "edges_bcc.jsonl"),                bcc_edges)
else:
    print(f"  {'0':>9}  →  edges_bcc.jsonl  (skipped — no BCC data)")
write_jsonl(os.path.join(OUT_DIR, "edges_replied_to.jsonl"),             replied_to_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_same_thread.jsonl"),            same_thread_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_communicates_with.jsonl"),      communicates_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_works_with.jsonl"),             works_with_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_forwarded_to.jsonl"),           forwarded_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_same_domain.jsonl"),            same_domain_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_keyword_mention.jsonl"),        keyword_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_discusses_topic.jsonl"),        discusses_edges)
write_jsonl(os.path.join(OUT_DIR, "edges_person_interest_topic.jsonl"),  person_interest_edges)

print(f"\nSummary:")
print(f"  COMMUNICATES_WITH                        : {len(communicates_edges):,}")
print(f"  WORKS_WITH (≥{MIN_WORKS_WITH} exchanges)             : {len(works_with_edges):,}")
print(f"  DISCUSSES_TOPIC                          : {len(discusses_edges):,}")
print(f"  PERSON_INTEREST_TOPIC                    : {len(person_interest_edges):,}")
print(f"  BCC edges                                : {len(bcc_edges):,}")
print(f"  COMMUNICATES_WITH edges with topic_overlap: "
      f"{sum(1 for e in communicates_edges if e['topic_overlap']):,}")
print("Done.")
