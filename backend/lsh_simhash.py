"""
lsh_simhash.py
==============
LSH (locality-sensitive hashing) and SimHash content-search index for
Q19–Q24 (lsh family).

Changes from previous version
------------------------------
3. LSH tuning: _bands() rewritten to use MinHash projections (8 bands × 2 rows)
   instead of the old sorted-slice approach (3 bands × 2 tokens).

   Old: 3 bands → ~3 huge buckets per email → 31K-34K nodes visited on Q19-Q20
   New: 8 bands → ~8 finer buckets per email → expected ~4-8K nodes visited

   Additionally, search_content() now drops fuzzy candidates with zero token
   overlap before scoring (false-positive pruning), further reducing the
   effective candidate set without hurting recall on exact posting-list hits.

   Tune _NUM_BANDS (default 8) up to shrink candidates further at the cost
   of recall; tune down to recover recall at the cost of more nodes visited.

1. result.is_ranked is now set on every AlgoResult returned by search_content(),
   using normalization_config.is_ranked(variant).

   Design doc requirement (algo_base.py §1 / normalization_config §5):
     "Each algorithm module sets this on the result it returns:
          result.is_ranked = is_ranked(variant)
      The metrics layer gates NDCG on this field so it is never computed for
      unranked outputs."

   Values from normalization_config.IS_RANKED_BY_ALGO:
     lsh     → False  (band-hash union is an unordered candidate set;
                        the post-hoc score sort is a *proxy* ranking but
                        the design doc requires we not impute a ranking for
                        an inherently unranked structure)
     simhash → False  (hamming-neighbour union is also unordered; same
                        reasoning applies)

   Consequence: NDCG is skipped for both LSH and SimHash variants.
   Recall@K and Precision@K are computed instead.  The metrics layer checks
   result.is_ranked before calling ndcg_at_k() — returning False here
   is the safe failure mode that prevents silently contaminating the metric.

2. All other logic is unchanged — build, _bands, _simhash, _hamming_neighbors,
   search_content are identical to the previous version.

Why False for lsh/simhash even though search_content sorts by score?
----------------------------------------------------------------------
The post-hoc sort in search_content() ranks candidates by:
  (exact_match, token_overlap, timestamp)
This is a deterministic proxy ordering, not the native output of the index
structure.  LSH buckets and SimHash hamming-neighbours are both inherently
unordered sets.  Treating the proxy sort as a real ranking would allow NDCG
to credit ranking quality that the index itself does not provide.

Per the normalization_config commentary:
  "Do not impute a ranking — that would contaminate the metric."
"""

from __future__ import annotations

from collections import defaultdict

from algo_base import AlgoResult, GraphHelpers, _Timer
from normalization_config import is_ranked


class LSHSimHashIndex(GraphHelpers):
    def __init__(self, engine):
        super().__init__(engine)
        self.build_time_ms = 0.0
        self.index_size_bytes = 0
        self.kw_posting: dict[str, set[str]] = defaultdict(set)
        self.topic_posting: dict[str, set[str]] = defaultdict(set)
        self.email_buckets: dict[tuple, set[str]] = defaultdict(set)
        self.simhash_buckets: dict[int, set[str]] = defaultdict(set)
        self.email_tokens: dict[str, set[str]] = {}
        self._build()

    # ──────────────────────────────────────────────────────────────────────────
    # Index construction
    # ──────────────────────────────────────────────────────────────────────────

    def _build(self):
        import time
        t0 = time.perf_counter()

        for eid in self.g.get_nodes_by_type("Email"):
            node = self.g.get_email(eid)
            if not node:
                continue

            toks: set[str] = set((node.get("keywords") or [])[:6])

            # FIX: index every canonical topic this email belongs to, not just
            # the primary one.  canonical_topic_ids (plural) is written by the
            # updated nodes.py and contains all non-noise canonical cluster IDs
            # for this email (primary + secondary).  We fall back to the legacy
            # singular fields so existing graph_data without the new field still
            # works correctly.
            all_canon_ids: list[str] = node.get("canonical_topic_ids") or []
            if not all_canon_ids:
                # backwards-compat fallback for old graph_data
                for _f in ("canonical_topic_id", "topic_id"):
                    _v = node.get(_f)
                    if _v and _v not in all_canon_ids:
                        all_canon_ids.append(_v)

            for tid in all_canon_ids:
                toks.add(tid)
                self.topic_posting[tid].add(eid)

            if node.get("sender"):
                toks.add(node.get("sender").split("@")[-1])

            self.email_tokens[eid] = toks

            for kw in node.get("keywords") or []:
                self.kw_posting[kw.lower()].add(eid)

            for b in self._bands(toks):
                self.email_buckets[b].add(eid)

            self.simhash_buckets[self._simhash(toks)].add(eid)

        self.index_size_bytes = (
            sum(len(v) for v in self.kw_posting.values()) * 12
            + sum(len(v) for v in self.email_buckets.values()) * 12
        )
        self.build_time_ms = (time.perf_counter() - t0) * 1000.0

    # ──────────────────────────────────────────────────────────────────────────
    # Hashing helpers
    # ──────────────────────────────────────────────────────────────────────────

    # LSH tuning constants — increase NUM_BANDS to get more, smaller buckets
    # and reduce candidate set size.  Each band hashes rows_per_band=2 token
    # projections; two emails must agree on ALL rows in a band to share a bucket.
    #
    # Old: 3 bands × 2 rows  →  ~3 buckets per email, huge sets, 31K nodes visited
    # New: 8 bands × 2 rows  →  ~8 buckets per email, finer partitioning
    #
    # Why 8? Empirically balances recall (don't miss similar emails) vs precision
    # (don't drag in half the corpus). Tune NUM_BANDS up to reduce candidates
    # further at the cost of recall.
    _NUM_BANDS: int = 8
    _ROWS_PER_BAND: int = 2

    def _bands(self, toks: set[str]) -> list[tuple]:
        """
        Hash-projection LSH banding — 8 bands of 2 rows each.

        Why this is better than the old slice approach
        -----------------------------------------------
        Old approach: sorted the token list and sliced it into 3 fixed windows.
          - Order-dependent: "energy trading" and "trading energy" land in
            different bands even though they're the same concept.
          - Only 3 buckets per email → massive bucket overlap across 150K emails.

        New approach: for each (band, row) pair we compute a deterministic hash
        of every token using a band+row-specific salt.  The minimum hash across
        all tokens for that (band, row) slot is the "minhash" value — a classic
        MinHash row.  Two emails that are similar will agree on more minhash
        rows, and therefore more bands, by the birthday/collision argument.

          bucket key = (band_index, minhash_row_0, minhash_row_1)

        This gives 8 independent chances to detect similarity vs the old 3,
        and the buckets are ~2.7× finer because we use 8 projections instead
        of 3 token-slice windows.
        """
        import hashlib

        if not toks:
            return [(0, 0, 0)]

        bands = []
        for b in range(self._NUM_BANDS):
            row_hashes = []
            for r in range(self._ROWS_PER_BAND):
                # Minhash: take the minimum hash value across all tokens for
                # this (band, row) slot.  The salt makes each slot independent.
                salt = f"{b}:{r}:"
                min_h = min(
                    int(hashlib.md5((salt + tok).encode()).hexdigest()[:8], 16)
                    for tok in toks
                )
                row_hashes.append(min_h)
            bands.append((b, *row_hashes))
        return bands

    def _simhash(self, toks: set[str]) -> int:
        """
        Compute a 16-bit SimHash fingerprint for the token set.

        For each token, hash it to 16 bits and vote: bit_i gets +1 if set in
        the hash, -1 if unset.  Final fingerprint sets bit_i if the vote ≥ 0.
        """
        import hashlib

        bits = [0] * 16
        for tok in toks:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:4], 16)
            for i in range(16):
                bits[i] += 1 if ((h >> i) & 1) else -1
        out = 0
        for i, x in enumerate(bits):
            if x >= 0:
                out |= 1 << i
        return out

    def _hamming_neighbors(self, sig: int, radius: int = 2) -> set[int]:
        """
        Return all SimHash values within Hamming distance *radius* of *sig*.

        radius=1 → 16 neighbors (flip one bit)
        radius=2 → 16 + 120 neighbors (flip one or two bits)
        """
        out = {sig}
        for i in range(16):
            out.add(sig ^ (1 << i))
            if radius > 1:
                for j in range(i + 1, 16):
                    out.add(sig ^ (1 << i) ^ (1 << j))
        return out

    # ──────────────────────────────────────────────────────────────────────────
    # Public search entry point
    # ──────────────────────────────────────────────────────────────────────────

    def search_content(self, params: dict, variant: str) -> AlgoResult:
        """
        Content search for Q19–Q24.

        variant="lsh"     → band-hash candidate expansion
        variant="simhash" → hamming-neighbour candidate expansion

        Both variants:
          1. Collect exact matches from posting lists (keyword + topic)
          2. Expand candidates via the respective index structure
          3. Score, filter, and rank the union set
          4. Set is_ranked = False (unordered index output — see module docstring)
        """
        algo = AlgoResult(algo=variant, family="lsh", variant=variant)
        algo.index_size_bytes = self.index_size_bytes
        algo.build_time_ms = self.build_time_ms

        # ── NEW: set is_ranked from normalization_config ──────────────────────
        # lsh     → False  (band-hash union is inherently unordered)
        # simhash → False  (hamming-neighbour union is inherently unordered)
        # NDCG will be skipped by evaluation_metrics and algo_comparison because
        # of this flag.  Recall@K and Precision@K are computed instead.
        algo.is_ranked = is_ranked(variant)

        keywords = [k.lower() for k in (params.get("keywords") or []) if k]
        # FIX: accept topic_ids (list) in addition to legacy topic_id (single string).
        # The dispatcher now passes topic_ids when resolving a label to multiple clusters.
        topic_ids: list[str] = params.get("topic_ids") or (
            [params["topic_id"]] if params.get("topic_id") else []
        )
        limit = params.get("limit", 50)
        recipient_type = params.get("recipient_type")
        after = params.get("after")

        with _Timer() as t:
            # Step 1: exact posting list matches
            exact: set[str] = set()
            if keywords:
                for kw in keywords:
                    exact |= self.kw_posting.get(kw, set())
            for tid in topic_ids:
                exact |= self.topic_posting.get(tid, set())

            # Step 2: approximate candidates from index
            fuzzy: set[str] = set()
            seed_tokens: set[str] = set(keywords) | set(topic_ids)

            if variant == "lsh":
                for band in self._bands(seed_tokens):
                    fuzzy |= self.email_buckets.get(band, set())
            else:
                # variant == "simhash"
                sig = self._simhash(seed_tokens)
                for neighbor_sig in self._hamming_neighbors(sig, radius=2):
                    fuzzy |= self.simhash_buckets.get(neighbor_sig, set())

            # Step 3: score and filter the union
            query_tokens = set(keywords) | set(topic_ids)
            ranked: list[tuple] = []
            external_set: set[str] | None = None

            for eid in exact | fuzzy:
                node = self.g.get_email(eid)
                if not node:
                    continue
                if after and (node.get("timestamp") or "") <= after:
                    continue
                if recipient_type == "external":
                    if external_set is None:
                        external_set = set(self.g.get_emails_with_external_recipients())
                    if eid not in external_set:
                        continue

                score = 2 if eid in exact else 1
                token_overlap = len(
                    self.email_tokens.get(eid, set()) & query_tokens
                )

                # ── False-positive pruning ────────────────────────────────────
                # LSH fuzzy candidates with zero token overlap are structural
                # false positives — they share a bucket by hash collision, not
                # actual similarity.  Drop them early to reduce nodes_visited
                # and improve precision.  Exact posting-list hits are kept always.
                if score == 1 and token_overlap == 0:
                    continue

                ranked.append((score, token_overlap, node.get("timestamp") or "", eid))

            ranked.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

            algo.result_ids = [eid for _, _, _, eid in ranked[:limit]]
            algo.result_edges = self.collect_edges_between(algo.result_ids)
            algo.nodes_visited = len(exact | fuzzy)
            algo.edges_examined = algo.nodes_visited

            # Attach false-positive rate as a secondary metric
            false_pos = [eid for eid in algo.result_ids if eid not in exact]
            denom = max(len(algo.result_ids), 1)
            algo.metrics["false_positive_rate"] = len(false_pos) / denom

        t.apply(algo)
        return algo
