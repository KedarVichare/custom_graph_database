# 298B Final — Directory Walkthrough

This directory is an **Enron email graph system**: it builds graph nodes/edges from enriched email data, loads them into an in-memory graph engine, runs 40 query types, compares paired algorithms, and serves everything through a FastAPI API.

## 1. Top-level directory

- `graph_data/` — main codebase (all Python source + API + graph JSONL data folder).
- `graph_data.zip` — archived copy of graph-related assets.
- `edges_keyword_mention.jsonl` and `edges_person_interest_topic.jsonl` — large edge files currently at root.

## 2. Core architecture inside `graph_data/`

### API and query pipeline

- `main.py` — FastAPI app with endpoints:
  - `POST /query`
  - `GET /health`
  - `GET /engine/stats`
  - `GET /eval/clip-rate`
  - `GET /eval/stability/{family}/{query_id}`
  - `GET /schema`
- `query_layer.py` — public entrypoint `run_query(raw, explicit_query_id=None)`.
- `query_parser.py` — regex parser for the 40-query DSL.
- `query_dispatcher.py` — routes parsed query types to handlers and returns nodes/edges/meta.

### Graph data layer

- `graph_engine.py` — singleton in-memory property graph.
  - Loads JSONL nodes/edges in 4 passes.
  - Builds indexes (email→person, topic/keyword/thread indexes, pair indexes, reply-tree indexes).
  - Exposes fast lookups/traversal methods used by dispatcher and algorithms.

### Algorithms + evaluation

- `search_algorithms.py` — orchestrates family runs and per-query comparisons; caches built indexes in `index_cache/*.pkl`.
- Family implementations:
  - `hnsw_nsg.py` (HNSW vs NSG)
  - `scann_ivf.py` (ScaNN vs IVF-Flat)
  - `lsh_simhash.py` (LSH vs SimHash)
  - `annoy_vptree.py` (Annoy vs VP-Tree)
- Ground truth + metrics + comparison:
  - `ground_truth_solvers.py`
  - `evaluation_metrics.py`
  - `algo_comparison.py`
  - `algo_base.py` (shared result types/helpers)
  - `query_trace.py` (backend/frontend latency trace schema)
  - `normalization_config.py` (single source of constants: K per family, depth caps, ranking flags, etc.)

### Data generation scripts

- `nodes.py` — builds node JSONL files from enriched/threaded batches.
- `derive_edges.py` — builds edge JSONL files from the same source.

## 3. Data flow (end to end)

1. **Raw enriched batch files** (external pipeline output) are consumed by `nodes.py` and `derive_edges.py`.
2. They emit graph JSONL files under `graph_data/graph_data/` (nodes + most edges).
3. `graph_engine.py` loads those JSONLs into memory and builds indexes.
4. API receives query text via `POST /query`.
5. `query_parser.py` parses it into a query type + params.
6. `query_dispatcher.py` executes:
   - Q1–Q30: algorithm-family execution + ground truth + metrics/comparison.
   - Q31–Q40: index-only lookups with metrics wrapper.
7. Response returns:
   - `nodes`, `edges`, `meta`, `error`.

## 4. Query families in this codebase

- **Q1–Q10:** HNSW family (neighbor traversal)
- **Q11–Q18:** ScaNN family (path/cluster logic)
- **Q19–Q24:** LSH family (content and fingerprint retrieval)
- **Q25–Q30:** Annoy family (vector similarity over person feature vectors)
- **Q31–Q40:** Index-only exact/sorted lookups

## 5. What each big file is responsible for

- `main.py` — runtime API server + startup warmup (repeated runs for stability stats).
- `query_dispatcher.py` — concrete implementation of all 40 query handlers.
- `graph_engine.py` — storage/indexing backbone.
- `search_algorithms.py` — algorithm runner, compares primary vs secondary algorithm for each family.
- `ground_truth_solvers.py` — exact reference answers used for recall/quality metrics.
- `evaluation_metrics.py` — backend/frontend/family-specific metric blocks.
- `algo_comparison.py` — latency/recall deltas, winners, stability, overlap.

## 6. Current directory observations

- `graph_engine.py` contains a long commented historical section at the top; active implementation starts later in the same file.
- `graph_data/graph_data/` contains most graph JSONLs (nodes, sent/to/cc/reply/thread/etc.).
- `edges_keyword_mention.jsonl` and `edges_person_interest_topic.jsonl` are at repo root, not in `graph_data/graph_data/` where `graph_engine.py` expects required edge files.

## 7. Scale snapshot (from current files)

- Python files in `graph_data/`: ~12k+ lines total.
- JSONL records in `graph_data/graph_data/`: ~3.6M lines total.
- Root-level extra edge files:
  - `edges_keyword_mention.jsonl`: 3,647,232 lines
  - `edges_person_interest_topic.jsonl`: 1,331,966 lines

