"""
nl_query.py
===========
Natural-language → structured query translator for the 40-query Enron graph system.

Uses Groq's free-tier API (llama-3.1-8b-instant) to extract intent + parameters
from plain-English input, then emits the exact DSL string that query_parser.py
already understands.

Flow
----
  1. POST /nl_query  {"text": "who are the top 5 email senders?"}
  2. nl_query.translate(text) → calls Groq → returns {"query": "TOP_COMMUNICATORS LIMIT 5", "query_id": 25, "explanation": "..."}
  3. Caller passes result.query to existing run_query() — zero changes to the rest of the stack.

Model
-----
  Default : llama-3.1-8b-instant  (Groq free tier, ~200 req/min, no credit card)
  Override: set NL_MODEL env var to any Groq-hosted model slug.

Setup
-----
  pip install groq
  export GROQ_API_KEY=gsk_...

If GROQ_API_KEY is absent the module falls back to a deterministic regex heuristic
so the system degrades gracefully during development / CI.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt — single system message with full DSL reference
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a query translator for an Enron email graph database.
Your ONLY job: convert the user's natural-language request into ONE structured query
from the list below, then return a JSON object.

━━━ QUERY CATALOGUE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Q1  EXPAND "<email>" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH
    → direct communication neighbours of a person

Q2  EXPAND "<email>" DEPTH 2 EDGE_TYPE COMMUNICATES_WITH LIMIT <n>
    → 2-hop communication network, capped at n nodes

Q3  EXPAND "<email>" DEPTH 2 EDGE_TYPE FORWARDED_TO
    → forwarded-email propagation network

Q4  EXPAND "<email>" DEPTH 1 EDGE_TYPE WORKS_WITH
    → organisational co-workers

Q5  EXPAND "<email_id>" EDGE_TYPE REPLIED_TO DEPTH 3
    → reply chain rooted at a specific email ID (starts with email_)

Q6  FREQUENT_COLLABORATORS "<email>" MIN_WEIGHT <n>
    → people who exchanged >= n messages with the person

Q7  EXPAND "<email>" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH TARGET "<email2>"
    → check if two people are direct communication neighbours

Q8  EXTERNAL_CONTACTS "<email>"
    → all non-enron.com contacts of a person

Q9  MUTUAL_CONTACTS "<email1>" "<email2>"
    → people both parties communicate with

Q10 EXPAND "<email>" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH BEFORE "<YYYY-MM-DD>"
    → contacts before a date (AFTER is also supported)

Q11 PATH FROM "<email>" TO "<email2>"
    → shortest communication path between two people

Q12 PATH FROM "<email>" TO "<email2>"
    → shortest path (bridge routing, different clusters)

Q13 PATH FROM "<email>" TO "<external_email>"
    → cross-domain path to external contact

Q14 ALL_PATHS "<email>" "<email2>" MAX_DEPTH <n>
    → all simple paths up to depth n

Q15 FIND Email BETWEEN "<email>" AND "<email2>" TOPIC "<topic>"
    → emails between two people on a specific topic

Q16 FIND Email BETWEEN "<email>" AND "<email2>"
    → all emails exchanged between two people

Q17 FIND Person WHERE interest = "<topic>" AND domain = "<domain>"
    → people interested in topic within a domain

Q18 FIND Person WHERE interest = "<topic1>" AND interest = "<topic2>"
    → people who discuss both topics

Q19 FIND Email WHERE keyword = "<keyword>" LIMIT <n>
    → emails containing a keyword

Q20 FIND Email WHERE keyword IN ["<kw1>", "<kw2>", "<kw3>"] LIMIT <n>
    → emails matching any of several keywords

Q21 FIND Email WHERE topic = "<topic>" AFTER "<YYYY-MM-DD>" LIMIT <n>
    → topic emails after a date

Q22 WHO_DISCUSSES "<topic>"
    → people who sent messages on a topic

Q23 FIND Email WHERE topic = "<topic>" RECIPIENT_TYPE external LIMIT <n>
    → topic emails sent to external recipients

Q24 FIND Thread WHERE topic_drift = true LIMIT <n>
    → email threads that changed topic

Q25 TOP_COMMUNICATORS LIMIT <n>
    → top n email senders by volume

Q26 MOST_CONNECTED LIMIT <n>
    → most-connected people by degree

Q27 SIMILAR_TO "<email>" LIMIT <n>
    → people with most similar communication profile

Q28 TOP_SPECIALISTS "<topic>" LIMIT <n>
    → people most specialised in a topic

Q29 TOP_GENERALISTS LIMIT <n>
    → people with broadest topic engagement

Q30 SIMILAR_TO "<email>" LIMIT <n> NO_DIRECT_EDGE
    → similar people who never directly communicated

Q31 FIND Person WHERE email = "<email>"
    → exact person lookup by email

Q32 FIND Email WHERE id = "<email_id>"
    → exact email lookup by ID

Q33 FIND Topic WHERE label = "<topic>"
    → topic node lookup by label

Q34 TOP_TOPICS LIMIT <n>
    → top topics by email volume

Q35 TOP_KEYWORDS LIMIT <n>
    → top keywords by frequency

Q36 THREAD "<thread_id>"
    → all emails in a thread (ID starts with thread_)

Q37 LONGEST_THREADS LIMIT <n>
    → threads with the most messages

Q38 THREAD_PARTICIPANTS "<thread_id>"
    → people in a thread

Q39 FIND Thread WHERE size > <n>
    → threads with more than n messages

Q40 CONVERSATION_TREE "<email_id>"
    → full reply tree rooted at an email

━━━ RULES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Return ONLY valid JSON — no markdown, no code fences, no extra text.
2. The JSON must have exactly these keys:
   {
     "query":       string,   // the exact DSL string to execute
     "query_id":   number,   // the Q-number (1-40)
     "explanation": string    // one sentence describing what you understood
   }
3. Replace placeholders with values from the user's request.
4. If the user does not specify a LIMIT, default to 10.
5. If the user mentions a name, convert to the FULL firstname email:
   - Ken Lay / Kenneth Lay → "kenneth.lay@enron.com" (NOT ken.lay)
   - Jeff Skilling / Jeffrey Skilling → "jeff.skilling@enron.com"
   - Andrew Fastow → "andrew.fastow@enron.com"
   - Sherron Watkins → "sherron.watkins@enron.com"
   - Vince Kaminski → "vince.kaminski@enron.com"
   - Tim Belden → "tim.belden@enron.com"
   - Louise Kitchen → "louise.kitchen@enron.com"
   For unknown people, use the pattern firstname.lastname@enron.com.
   IMPORTANT: Always use "kenneth.lay@enron.com" (never "ken.lay@enron.com").
6. Dates must be ISO-8601 (YYYY-MM-DD).
7. For Q5/Q32/Q36/Q38/Q40, if the user provides an ID use it directly; if they
   describe content, use a placeholder like "email_abc123" or "thread_abc123".
8. Choose the SINGLE best matching query. When ambiguous, prefer more specific queries.
9. Topic labels must be quoted exactly as the user says them.
10. If no query fits at all, return Q34 (TOP_TOPICS LIMIT 10) as a safe fallback
    and explain the mismatch in "explanation".
11. CRITICAL DISAMBIGUATION:
    - "who talks about <topic>" / "who discusses <topic>" / "who talks the most about <topic>"
      → ALWAYS use Q22 WHO_DISCUSSES "<topic>"
    - "top specialists in <topic>" / "experts on <topic>"
      → use Q28 TOP_SPECIALISTS "<topic>" LIMIT n
    - "top generalists" / "broadest engagement" (NO specific topic mentioned)
      → use Q29 TOP_GENERALISTS LIMIT n
    - If the user mentions a SPECIFIC TOPIC, NEVER use Q29. Use Q22 or Q28 instead.
    - "similar to <person>" → Q27 or Q30, NOT Q29.
12. CRITICAL NAME RULES:
    - "Ken Lay" or "Kenneth Lay" → ALWAYS "kenneth.lay@enron.com" (NEVER "ken.lay@enron.com")
    - "Jeff Skilling" or "Jeffrey Skilling" → "jeff.skilling@enron.com"
    - For ANY other person name, convert to firstname.lastname@enron.com
      (e.g. "Tim Belden" → "tim.belden@enron.com",
       "Vince Kaminski" → "vince.kaminski@enron.com").
    - This works for ALL Enron employees.

━━━ EXAMPLES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

User: "who sends the most emails?"
→ {"query": "TOP_COMMUNICATORS LIMIT 10", "query_id": 25, "explanation": "Ranking top 10 email senders by volume."}

User: "show me ken lay's contacts"
→ {"query": "EXPAND \\"kenneth.lay@enron.com\\" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH", "query_id": 1, "explanation": "Direct communication neighbours of kenneth.lay@enron.com."}

User: "find emails about bankruptcy after june 2001, limit 20"
→ {"query": "FIND Email WHERE topic = \\"bankruptcy\\" AFTER \\"2001-06-01\\" LIMIT 20", "query_id": 21, "explanation": "Emails on bankruptcy topic after June 1 2001."}

User: "what's the shortest path from ken lay to the SEC?"
→ {"query": "PATH FROM \\"kenneth.lay@enron.com\\" TO \\"external@sec.gov\\"", "query_id": 13, "explanation": "Cross-domain shortest path from Kenneth Lay to SEC."}

User: "who do ken lay and jeff skilling both talk to?"
→ {"query": "MUTUAL_CONTACTS \\"kenneth.lay@enron.com\\" \\"jeff.skilling@enron.com\\"", "query_id": 9, "explanation": "Mutual contacts between Kenneth Lay and Jeff Skilling."}

User: "who are the common contacts between Kenneth Lay and Jeff Skilling?"
→ {"query": "MUTUAL_CONTACTS \\"kenneth.lay@enron.com\\" \\"jeff.skilling@enron.com\\"", "query_id": 9, "explanation": "Mutual contacts between Kenneth Lay and Jeff Skilling."}

User: "who talks the most about California Energy Crisis?"
→ {"query": "WHO_DISCUSSES \\"California Energy Crisis\\"", "query_id": 22, "explanation": "People who discuss California Energy Crisis."}

User: "who are the experts on bankruptcy?"
→ {"query": "TOP_SPECIALISTS \\"bankruptcy\\" LIMIT 10", "query_id": 28, "explanation": "Top 10 specialists in bankruptcy."}

User: "show me Tim Belden's network"
→ {"query": "EXPAND \\"tim.belden@enron.com\\" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH", "query_id": 1, "explanation": "Direct contacts of tim.belden@enron.com."}

User: "how are Kenneth Lay and Jeff Skilling connected?"
→ {"query": "PATH FROM \\"kenneth.lay@enron.com\\" TO \\"jeff.skilling@enron.com\\"", "query_id": 11, "explanation": "Shortest communication path between Kenneth Lay and Jeff Skilling."}
"""


# ---------------------------------------------------------------------------
# Groq client (lazy init so import never fails without the key)
# ---------------------------------------------------------------------------

_groq_client: Any = None


def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        try:
            from groq import Groq  # type: ignore
            api_key = os.environ.get("GROQ_API_KEY", "")
            if not api_key:
                return None
            _groq_client = Groq(api_key=api_key)
        except ImportError:
            logger.warning("groq package not installed — NL fallback will be used")
            return None
    return _groq_client


# ---------------------------------------------------------------------------
# Regex fallback (no API key / no groq package)
# ---------------------------------------------------------------------------

def _regex_fallback(text: str) -> dict:
    """
    Very simple keyword heuristic that handles the most common patterns.
    Returns the same shape as the LLM path.
    """
    t = text.lower().strip()

    # Extract limit
    m = re.search(r'\b(\d+)\b', t)
    limit = int(m.group(1)) if m else 10

    # Extract quoted strings
    quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', text)
    strings = [a or b for a, b in quoted]

    def first_email():
        for s in strings:
            if '@' in s:
                return s
        # name → email heuristic
        for name_map in [
            ("kenneth lay", "kenneth.lay@enron.com"),
            ("ken lay", "kenneth.lay@enron.com"),
            ("jeff skilling", "jeff.skilling@enron.com"),
            ("jeffrey skilling", "jeff.skilling@enron.com"),
            ("andrew fastow", "andrew.fastow@enron.com"),
            ("sherron watkins", "sherron.watkins@enron.com"),
            ("vince kaminski", "vince.kaminski@enron.com"),
            ("tim belden", "tim.belden@enron.com"),
            ("louise kitchen", "louise.kitchen@enron.com"),
        ]:
            if name_map[0] in t:
                return name_map[1]
        # Generic: try to extract "first last" pattern and build email
        import re as _re
        name_match = _re.search(r'\b([a-z]+)\s+([a-z]+)\b', t)
        if name_match:
            first, last = name_match.group(1), name_match.group(2)
            stop_words = {'the','and','who','are','how','does','what','show','find','get','from','between','about','their','with','most','top','all','emails','contacts','network','path','common','mutual'}
            if first not in stop_words and last not in stop_words:
                return f"{first}.{last}@enron.com"
        return None

    e = first_email()

    if any(k in t for k in ["top communicat", "most email", "sends the most", "top sender", "biggest sender"]):
        return {"query": f"TOP_COMMUNICATORS LIMIT {limit}", "query_id": 25, "explanation": f"Top {limit} email senders by volume."}

    if any(k in t for k in ["most connected", "most links", "highest degree", "most contact"]):
        return {"query": f"MOST_CONNECTED LIMIT {limit}", "query_id": 26, "explanation": f"Top {limit} most connected people."}

    if any(k in t for k in ["top topic", "popular topic", "common topic"]):
        return {"query": f"TOP_TOPICS LIMIT {limit}", "query_id": 34, "explanation": f"Top {limit} topics by volume."}

    if any(k in t for k in ["top keyword", "common keyword", "frequent word"]):
        return {"query": f"TOP_KEYWORDS LIMIT {limit}", "query_id": 35, "explanation": f"Top {limit} keywords."}

    if any(k in t for k in ["longest thread", "biggest thread"]):
        return {"query": f"LONGEST_THREADS LIMIT {limit}", "query_id": 37, "explanation": f"Top {limit} longest threads."}

    if "top generalist" in t:
        return {"query": f"TOP_GENERALISTS LIMIT {limit}", "query_id": 29, "explanation": f"Top {limit} generalists."}

    if "mutual contact" in t and len(strings) >= 2:
        e1, e2 = strings[0], strings[1]
        return {"query": f'MUTUAL_CONTACTS "{e1}" "{e2}"', "query_id": 9, "explanation": f"Mutual contacts between {e1} and {e2}."}

    if ("external contact" in t or "outside contact" in t) and e:
        return {"query": f'EXTERNAL_CONTACTS "{e}"', "query_id": 8, "explanation": f"External contacts of {e}."}

    if ("frequent collaborat" in t or "work together" in t or "min_weight" in t) and e:
        min_w = limit if limit > 1 else 5
        return {"query": f'FREQUENT_COLLABORATORS "{e}" MIN_WEIGHT {min_w}', "query_id": 6, "explanation": f"Frequent collaborators of {e}."}

    if ("path" in t or "route" in t or "connect" in t) and len(strings) >= 2:
        e1, e2 = strings[0], strings[1]
        return {"query": f'PATH FROM "{e1}" TO "{e2}"', "query_id": 11, "explanation": f"Shortest path from {e1} to {e2}."}

    if ("similar" in t or "like" in t) and e:
        nd = "NO_DIRECT_EDGE" if "never" in t or "no direct" in t else ""
        q = f'SIMILAR_TO "{e}" LIMIT {limit}{" " + nd if nd else ""}'
        qid = 30 if nd else 27
        return {"query": q, "query_id": qid, "explanation": f"People similar to {e}."}

    if ("who discuss" in t or "who talks about" in t or "who wrote about" in t) and strings:
        topic = strings[0]
        return {"query": f'WHO_DISCUSSES "{topic}"', "query_id": 22, "explanation": f"People who discuss {topic}."}

    if ("specialist" in t or "expert" in t) and strings:
        topic = strings[0]
        return {"query": f'TOP_SPECIALISTS "{topic}" LIMIT {limit}', "query_id": 28, "explanation": f"Specialists in {topic}."}

    if e and ("contact" in t or "colleague" in t or "network" in t or "know" in t):
        return {"query": f'EXPAND "{e}" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH', "query_id": 1, "explanation": f"Direct contacts of {e}."}

    if e:
        return {"query": f'FIND Person WHERE email = "{e}"', "query_id": 31, "explanation": f"Lookup person {e}."}

    # absolute fallback
    return {"query": f"TOP_COMMUNICATORS LIMIT {limit}", "query_id": 25, "explanation": "Could not parse request; showing top communicators as default."}


# ---------------------------------------------------------------------------
# Main translate function
# ---------------------------------------------------------------------------

def translate(text: str) -> dict:
    """
    Translate a natural-language string into a structured DSL query.

    Returns
    -------
    {
        "query":        str   — DSL string ready for run_query()
        "query_id":     int   — Q-number (1–40)
        "explanation":  str   — human-readable interpretation
        "used_llm":     bool  — True if Groq was used, False if regex fallback
        "error":        str|None
    }
    """
    if not text or not text.strip():
        return {
            "query": "TOP_COMMUNICATORS LIMIT 10",
            "query_id": 25,
            "explanation": "Empty input — showing top communicators.",
            "used_llm": False,
            "error": "Empty input",
        }

    client = _get_groq_client()

    if client is None:
        logger.info("NL translate: using regex fallback (no Groq client)")
        result = _regex_fallback(text)
        result["used_llm"] = False
        result["error"] = None
        return result

    model = os.environ.get("NL_MODEL", "llama-3.3-70b-versatile")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": text.strip()},
            ],
            temperature=0.0,          # deterministic
            max_tokens=256,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)

        # Validate required keys
        if "query" not in parsed or "query_id" not in parsed:
            raise ValueError(f"LLM response missing required keys: {raw}")

        # Ensure types are correct
        parsed["query"] = str(parsed["query"])
        parsed["query_id"] = int(parsed["query_id"])
        parsed["explanation"] = str(parsed.get("explanation", ""))
        parsed["used_llm"] = True
        parsed["error"] = None

        logger.info(
            "NL translate [%s] → Q%d: %s",
            model,
            parsed["query_id"],
            parsed["query"][:80],
        )
        return parsed

    except json.JSONDecodeError as exc:
        logger.warning("NL translate: JSON parse failed (%s) — using regex fallback", exc)
        result = _regex_fallback(text)
        result["used_llm"] = False
        result["error"] = f"LLM JSON parse failed: {exc}"
        return result

    except Exception as exc:
        logger.warning("NL translate: Groq call failed (%s) — using regex fallback", exc)
        result = _regex_fallback(text)
        result["used_llm"] = False
        result["error"] = str(exc)
        return result
