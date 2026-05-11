# Hierarchical-GraphDB

An interactive graph database and evaluation platform built on Enron email data. The project provides:

- A **FastAPI backend** that supports 40 structured graph queries, algorithm-pair comparisons, and metrics
- A **React + Vite frontend** for query execution, graph visualization, and metrics inspection
- **Natural-language to DSL translation** for querying in plain English

## What this project does

The system loads Enron-derived graph nodes and edges into an in-memory graph engine, executes query families across multiple algorithm pairs (HNSW/NSG, ScaNN/IVF, LSH/SimHash, Annoy/VP-Tree), and returns both graph results and evaluation metadata.

It supports:

- 40 query templates across traversal, path, content, similarity, and index lookups
- side-by-side algorithm traces and comparison metrics
- natural-language query translation via Groq (with deterministic fallback)

## Tech stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.10+, FastAPI, Uvicorn, Pydantic |
| Algorithms / Data | NumPy, SciPy, scikit-learn, sentence-transformers, HDBSCAN, Transformers, Torch |
| NL Translation | Groq API (`llama-3.1-8b-instant` by default), `python-dotenv` |
| Frontend | React 18, Vite, Zustand, `@xyflow/react` |
| Containerization | Docker, Docker Compose |

## Project structure

```text
Hierarchical-GraphDB/
├── backend/
│   ├── main.py                  # FastAPI app and endpoints
│   ├── graph_engine.py          # In-memory property graph + indexes
│   ├── query_parser.py          # DSL parser (40-query language)
│   ├── query_dispatcher.py      # Query routing and execution
│   ├── query_layer.py           # Public query entry point
│   ├── search_algorithms.py     # Algorithm runner/orchestration
│   ├── nl_query.py              # NL → DSL translation
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── components/          # Query panel, graph canvas, metrics, node details
│   │   ├── store/graphStore.js  # Client graph/query state
│   │   └── api/client.js        # API client helpers
│   ├── package.json
│   └── vite.config.js
├── docker-compose.yml
├── SETUP.md
└── .gitignore
```

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+ and npm
- Graph dataset files under `backend/graph_data/` (large files are intentionally gitignored)

### 1. Clone

```bash
git clone https://github.com/ChetanaMuralidharan/Hierarchical-GraphDB.git
cd Hierarchical-GraphDB
```

### 2. Backend install

```bash
cd backend
pip install -r requirements.txt
```

### 3. Frontend install

```bash
cd ../frontend
npm install
```

### 4. Environment

Create a root `.env` file if needed:

```env
# Optional: enable Groq-backed natural language translation
GROQ_API_KEY=

# Optional: run stability warmup at startup (default disabled)
ENABLE_WARMUP=0
```

## Run instructions

### Local development

1. Start backend:

```bash
cd backend
uvicorn main:app --port 8000
```

2. Start frontend in another terminal:

```bash
cd frontend
npm run dev
```

3. Open the app: `http://localhost:3000`

### Docker Compose

```bash
docker compose up --build
```

Default ports:

- Frontend: `3000`
- Backend API: `8000`

## Usage

### 1. Structured query mode

Use templates from the Query panel (loaded from `GET /schema`) or run DSL directly, for example:

```text
EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH
PATH FROM "ken.lay@enron.com" TO "jeff.skilling@enron.com"
TOP_COMMUNICATORS LIMIT 10
```

### 2. Natural-language mode

Ask in plain English (for example, “Who are the top communicators?”).  
The backend translates to DSL and executes through the same query pipeline.

### 3. Useful API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Service health check |
| `/schema` | GET | Full query templates and examples |
| `/query` | POST | Execute structured query |
| `/nl_query` | POST | Translate natural language and optionally execute |
| `/engine/stats` | GET | Graph and algorithm index stats |
| `/eval/clip-rate` | GET | Ground-truth K-clip diagnostics |
| `/eval/stability/{family}/{query_id}` | GET | Stability report by algorithm family/query |

## Author

**Kedar Vichare**  
GitHub: https://github.com/KedarVichare
