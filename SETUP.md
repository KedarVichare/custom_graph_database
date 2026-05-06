# Enron Email Graph System — Setup Guide

## Prerequisites

- **Python 3.10+** (Anaconda or system Python)
- **Node.js 18+** and npm
- **~4 GB RAM** available (the graph engine loads ~765K nodes and ~2.8M edges into memory)

## 1. Clone and checkout

```bash
git clone https://github.com/ChetanaMuralidharan/Hierarchical-GraphDB.git
cd Hierarchical-GraphDB
git checkout 298B
```

## 2. Get the graph data

The JSONL data files are too large for Git (~2.7 GB). You need to obtain the `graph_data/` folder separately and place it inside `backend/`:

```
backend/
  graph_data/
    nodes_person.jsonl
    nodes_email.jsonl
    nodes_thread.jsonl
    nodes_topic.jsonl
    nodes_org.jsonl
    nodes_keyword.jsonl
    edges_sent.jsonl
    edges_to.jsonl
    edges_cc.jsonl
    edges_bcc.jsonl
    edges_replied_to.jsonl
    edges_same_thread.jsonl
    edges_forwarded_to.jsonl
    edges_communicates_with.jsonl
    edges_works_with.jsonl
    edges_same_domain.jsonl
    edges_discusses_topic.jsonl
    (optional) edges_keyword_mention.jsonl
    (optional) edges_person_interest_topic.jsonl
```

> **Note:** `edges_keyword_mention.jsonl` (~647 MB) and `edges_person_interest_topic.jsonl` (~519 MB) are optional. The system runs without them but keyword-search queries (Q19-Q20) and person-interest queries (Q17-Q18, Q22, Q28) will return empty results.

## 3. Install backend dependencies

```bash
cd backend
pip install -r requirements.txt
```

## 4. Start the backend

```bash
cd backend
uvicorn main:app --port 8000
```

The first startup takes ~20-30 seconds while the graph engine loads all JSONL files and builds indexes. You will see progress logs:

```
[GraphEngine] Pass 1 — loading nodes...
[GraphEngine] Pass 2 — loading edges...
[GraphEngine] Pass 3 — building property indexes...
[GraphEngine] Pass 4 — building degree index...
[GraphEngine] Ready in 22.5s
  Total nodes : 765,589
  Total edges : 2,860,199
```

> **Important:** Do NOT use `--reload` flag. The file watcher triggers multiple engine reloads that compete for memory and freeze the system.

## 5. Install and start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend starts on `http://localhost:3000`. Vite proxies API requests to the backend at port 8000.

## 6. Using the app

1. Open `http://localhost:3000` in your browser
2. The left panel shows all 40 query templates organized by algorithm family
3. Click any template to load it, then click **Run Query**
4. The graph renders as interactive bubble nodes — click any node to expand its neighbors
5. The right panel shows evaluation metrics (algorithm traces, comparison, latency, recall)
6. Use **Reset View** to collapse back to the base graph

## Query families

| Family | Queries | Algorithm pair | Description |
|--------|---------|---------------|-------------|
| HNSW | Q1–Q10 | HNSW vs NSG | Neighbor traversal |
| ScaNN | Q11–Q18 | ScaNN vs IVF-Flat | Path + cluster logic |
| LSH | Q19–Q24 | LSH vs SimHash | Content/fingerprint retrieval |
| Annoy | Q25–Q30 | Annoy vs VP-Tree | Vector similarity |
| Index | Q31–Q40 | (none) | Exact hash/sorted lookups |

## API endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/query` | POST | Run any of the 40 structured queries |
| `/health` | GET | Liveness check |
| `/schema` | GET | All 40 query templates with examples |
| `/engine/stats` | GET | Graph size and algorithm index build times |
| `/eval/clip-rate` | GET | Ground-truth K-clip statistics |
| `/eval/stability/{family}/{query_id}` | GET | Per-algorithm stability report |

## Troubleshooting

- **Backend hangs on startup:** Make sure you're NOT using `--reload`. Also ensure you have enough free RAM (~4 GB).
- **Queries return 0 results:** Some queries depend on `edges_keyword_mention.jsonl` or `edges_person_interest_topic.jsonl`. If those files are absent, keyword and topic-interest queries will return empty.
- **First query is slow:** The first algorithm-family query (Q1-Q30) triggers index building for HNSW/ScaNN/LSH/Annoy. Subsequent queries reuse cached indexes and are faster.
- **Frontend shows "0 queries":** Refresh the page after the backend finishes loading. The schema endpoint must respond before templates appear.
