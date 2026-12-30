# Enterprise RAG & Semantic Cache Microservice

An asynchronous, production-grade Retrieval-Augmented Generation (RAG) backend service built with **FastAPI**, **Sentence Transformers**, **ChromaDB**, and **OpenRouter (Llama 3.2)**.

Engineered with non-blocking background document ingestion, document-scoped multi-tenancy, granular latency profiling, and a version-invalidated semantic cache that bypasses LLM inference for redundant queries.

---

## System Architecture

```text
[Client / API Consumer]
         │
         ├── POST /upload-pdf/  ──► [FastAPI BackgroundTasks]
         │                               │
         │                               ├── Text Extraction (pypdf)
         │                               ├── Overlapping Window Chunking (500 chars / 50 overlap)
         │                               ├── Dense Embeddings (384-d, all-MiniLM-L6-v2)
         │                               └── Upsert Vector + Doc Metadata ──► [ChromaDB: Knowledge Base]
         │
         └── POST /query/
                  │
                  ├── 1. Embed Query Vector (Local CPU: ~40ms)
                  │
                  ├── 2. Semantic Cache Check (Cosine Sim >= 0.92, Scoped & Versioned)
                  │         ├── [CACHE HIT]  ──► Return Cached Answer (Total Latency: ~45ms)
                  │         │
                  │         └── [CACHE MISS] ──► Query Knowledge Base (Top-K = 3)
                  │                                  │
                  │                                  ├── Build Grounded System Prompt
                  │                                  ├── Call LLM Inference (OpenRouter / Llama 3.2)
                  │                                  └── Write to Query Cache ──► Return Response
```

---

## Latency Profiling & Performance Breakdown

Observed real-world latency distribution during query execution:

| Operation | Component | Latency (ms) | % of Total Time |
|---|---|---|---|
| Query Vectorization | `all-MiniLM-L6-v2` (Local CPU) | ~44 ms | ~2.7% |
| Vector Similarity Search | `ChromaDB` (Local Persistent) | ~2 ms | ~0.1% |
| LLM Synthesis | Cloud API (Llama 3.2 via OpenRouter) | ~1,610 ms | **97.2%** |
| **Total Cold Request** | **End-to-End Pipeline** | **~1,656 ms** | **100%** |
| **Total Cache Hit** | **Semantic Cache Engine** | **~45 ms** | **~36x Speedup** |

---

## Key Engineering Decisions

1. **Local Embeddings over Hosted APIs:**
   * **Data Privacy:** Raw documents are transformed into vectors locally, preventing proprietary customer data from leaving the network perimeter.
   * **Cost & Determinism:** Avoids external API rate limits and round-trip egress latency for high-volume text ingestion.

2. **Scoped Multi-Tenancy (`doc_id` / `doc_scope`):**
   * Pre-filtering search (`where={"doc_id": doc_id}`) guarantees zero context leakage across different documents or user tenants.
   * Queries without a specified `doc_id` run against an isolated `"global"` corpus lane.

3. **Version-Based Cache Invalidation ($O(1)$):**
   * Rather than executing expensive synchronous deletions inside the vector index on document updates, each ingest bumps a monotonically increasing `doc_version`.
   * Cache hits require `cached_doc_version == active_doc_version`. Stale entries are immediately invalidated at zero performance cost.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload-pdf/` | Accepts PDF upload; dispatches async background embedding task; returns unique `doc_id`. |
| `POST` | `/query/` | Query RAG pipeline. Accepts optional `doc_id` for scoped retrieval. Returns answer + latency telemetry. |
| `DELETE` | `/cache/` | Admin invalidation endpoint. Bumps document version or global version to force cache misses. |

---

## Quickstart & Setup

### Prerequisites
* Python 3.10+
* Docker (optional)

### Local Setup
```bash
# Clone the repository
git clone https://github.com/your-username/enterprise-rag-engine.git
cd enterprise-rag-engine

# Setup virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Open .env and add your OPENROUTER_API_KEY
```

### Running the API
```bash
uvicorn app:app --port 8000
```
Open your browser to `http://127.0.0.1:8000/docs` for the interactive Swagger documentation.

### Docker Deployment
```bash
docker build -t enterprise-rag-engine .
docker run -p 8000:8000 --env-file .env enterprise-rag-engine
```