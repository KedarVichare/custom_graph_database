"""
query_parser.py
===============
Parser for the new 40-query Enron query language.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass
class ParsedQuery:
    query_type: str
    params: dict
    raw: str = ""


class QueryParser:
    def parse(self, raw: str) -> ParsedQuery:
        text = (raw or "").strip()
        try:
            return self._parse(text)
        except Exception as exc:
            return ParsedQuery("PARSE_ERROR", {"message": str(exc), "raw": text}, raw=text)

    def _q(self, pattern: str, text: str, flags: int = re.IGNORECASE):
        return re.fullmatch(pattern, text, flags)

    def _parse(self, text: str) -> ParsedQuery:
        m = self._q(r'EXPAND\s+"([^"]+)"\s+DEPTH\s+(\d+)\s+EDGE_TYPE\s+([A-Z_]+)(?:\s+LIMIT\s+(\d+))?(?:\s+TARGET\s+"([^"]+)")?(?:\s+BEFORE\s+"([^"]+)")?(?:\s+AFTER\s+"([^"]+)")?', text)
        if m:
            seed, depth, edge_type, limit, target, before, after = m.groups()
            return ParsedQuery("EXPAND", {
                "seed": seed, "depth": int(depth), "edge_types": [edge_type],
                "limit": int(limit) if limit else 50,
                "target": target, "before": before, "after": after,
            }, raw=text)

        m = self._q(r'FREQUENT_COLLABORATORS\s+"([^"]+)"\s+MIN_WEIGHT\s+(\d+)', text)
        if m:
            return ParsedQuery("FREQUENT_COLLABORATORS", {"email": m.group(1), "min_weight": int(m.group(2))}, raw=text)

        m = self._q(r'EXTERNAL_CONTACTS\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("EXTERNAL_CONTACTS", {"email": m.group(1)}, raw=text)

        m = self._q(r'RECEIVED_EMAILS\s+"([^"]+)"(?:\s+LIMIT\s+(\d+))?', text)
        if m:
            return ParsedQuery("RECEIVED_EMAILS", {"email": m.group(1), "limit": int(m.group(2)) if m.group(2) else 50}, raw=text)

        m = self._q(r'MUTUAL_CONTACTS\s+"([^"]+)"\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("MUTUAL_CONTACTS", {"email1": m.group(1), "email2": m.group(2)}, raw=text)

        m = self._q(r'PATH\s+FROM\s+"([^"]+)"\s+TO\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("PATH", {"from": m.group(1), "to": m.group(2)}, raw=text)

        m = self._q(r'ALL_PATHS\s+"([^"]+)"\s+"([^"]+)"\s+MAX_DEPTH\s+(\d+)', text)
        if m:
            return ParsedQuery("ALL_PATHS", {"from": m.group(1), "to": m.group(2), "max_depth": int(m.group(3))}, raw=text)

        m = self._q(r'FIND\s+Email\s+BETWEEN\s+"([^"]+)"\s+AND\s+"([^"]+)"\s+TOPIC\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("FIND_EMAIL_BETWEEN_TOPIC", {"email1": m.group(1), "email2": m.group(2), "topic": m.group(3)}, raw=text)

        m = self._q(r'FIND\s+Email\s+BETWEEN\s+"([^"]+)"\s+AND\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("FIND_EMAIL_BETWEEN", {"email1": m.group(1), "email2": m.group(2)}, raw=text)

        m = self._q(r'FIND\s+Person\s+WHERE\s+interest\s*=\s*"([^"]+)"\s+AND\s+domain\s*=\s*"([^"]+)"', text)
        if m:
            return ParsedQuery("FIND_PERSON_INTEREST_DOMAIN", {"topic": m.group(1), "domain": m.group(2)}, raw=text)

        m = self._q(r'FIND\s+Person\s+WHERE\s+interest\s*=\s*"([^"]+)"\s+AND\s+interest\s*=\s*"([^"]+)"', text)
        if m:
            return ParsedQuery("FIND_PERSON_TWO_INTERESTS", {"topic1": m.group(1), "topic2": m.group(2)}, raw=text)

        m = self._q(r'FIND\s+Email\s+WHERE\s+keyword\s*=\s*"([^"]+)"\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("FIND_EMAIL_BY_KEYWORD", {"keyword": m.group(1), "limit": int(m.group(2))}, raw=text)

        m = self._q(r'FIND\s+Email\s+WHERE\s+keyword\s+IN\s+(\[[^\]]+\])\s+LIMIT\s+(\d+)', text)
        if m:
            keywords = ast.literal_eval(m.group(1))
            return ParsedQuery("FIND_EMAIL_BY_KEYWORDS", {"keywords": list(keywords), "limit": int(m.group(2))}, raw=text)

        m = self._q(r'FIND\s+Email\s+WHERE\s+topic\s*=\s*"([^"]+)"\s+AFTER\s+"([^"]+)"\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("FIND_EMAIL_BY_TOPIC", {"topic": m.group(1), "after": m.group(2), "limit": int(m.group(3))}, raw=text)

        m = self._q(r'FIND\s+Email\s+WHERE\s+topic\s*=\s*"([^"]+)"\s+RECIPIENT_TYPE\s+(external|internal)\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("FIND_EMAIL_BY_TOPIC", {"topic": m.group(1), "recipient_type": m.group(2).lower(), "limit": int(m.group(3))}, raw=text)

        m = self._q(r'WHO_DISCUSSES\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("WHO_DISCUSSES", {"topic": m.group(1)}, raw=text)

        m = self._q(r'FIND\s+Thread\s+WHERE\s+topic_drift\s*=\s*true(?:\s+LIMIT\s+(\d+))?', text)
        if m:
            return ParsedQuery("FIND_THREAD_TOPIC_DRIFT", {"limit": int(m.group(1)) if m.group(1) else 20}, raw=text)

        m = self._q(r'TOP_COMMUNICATORS\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("TOP_COMMUNICATORS", {"limit": int(m.group(1))}, raw=text)

        m = self._q(r'MOST_CONNECTED\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("MOST_CONNECTED", {"limit": int(m.group(1))}, raw=text)

        m = self._q(r'SIMILAR_TO\s+"([^"]+)"\s+LIMIT\s+(\d+)(?:\s+(NO_DIRECT_EDGE))?', text)
        if m:
            return ParsedQuery("SIMILAR_TO", {"email": m.group(1), "limit": int(m.group(2)), "no_direct_edge": bool(m.group(3))}, raw=text)

        m = self._q(r'TOP_SPECIALISTS\s+"([^"]+)"\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("TOP_SPECIALISTS", {"topic": m.group(1), "limit": int(m.group(2))}, raw=text)

        m = self._q(r'TOP_GENERALISTS\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("TOP_GENERALISTS", {"limit": int(m.group(1))}, raw=text)

        m = self._q(r'FIND\s+Person\s+WHERE\s+email\s*=\s*"([^"]+)"', text)
        if m:
            return ParsedQuery("FIND_PERSON_BY_EMAIL", {"email": m.group(1)}, raw=text)

        m = self._q(r'FIND\s+Email\s+WHERE\s+id\s*=\s*"([^"]+)"', text)
        if m:
            return ParsedQuery("FIND_EMAIL_BY_ID", {"id": m.group(1)}, raw=text)

        m = self._q(r'FIND\s+Topic\s+WHERE\s+label\s*=\s*"([^"]+)"', text)
        if m:
            return ParsedQuery("FIND_TOPIC_BY_LABEL", {"label": m.group(1)}, raw=text)

        m = self._q(r'TOP_TOPICS\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("TOP_TOPICS", {"limit": int(m.group(1))}, raw=text)

        m = self._q(r'TOP_KEYWORDS\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("TOP_KEYWORDS", {"limit": int(m.group(1))}, raw=text)

        m = self._q(r'THREAD\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("THREAD", {"thread_id": m.group(1)}, raw=text)

        m = self._q(r'LONGEST_THREADS\s+LIMIT\s+(\d+)', text)
        if m:
            return ParsedQuery("LONGEST_THREADS", {"limit": int(m.group(1))}, raw=text)

        m = self._q(r'THREAD_PARTICIPANTS\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("THREAD_PARTICIPANTS", {"thread_id": m.group(1)}, raw=text)

        m = self._q(r'FIND\s+Thread\s+WHERE\s+size\s*(>|>=)\s*(\d+)', text)
        if m:
            return ParsedQuery("FIND_THREAD_BY_SIZE", {"operator": m.group(1), "value": int(m.group(2))}, raw=text)

        m = self._q(r'CONVERSATION_TREE\s+"([^"]+)"', text)
        if m:
            return ParsedQuery("CONVERSATION_TREE", {"email_id": m.group(1)}, raw=text)

        raise ValueError(f"Could not parse query: {text}")
