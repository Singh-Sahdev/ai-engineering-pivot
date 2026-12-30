import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional

from chromadb import PersistentClient
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL_NAME = os.getenv(
    "OPENROUTER_MODEL_NAME", "meta-llama/llama-3.2-1b-instruct:free"
)
CACHE_SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.92"))
STATE_PATH = Path("./cache_state.json")

if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY not set in environment.")


# ── persistent doc versions (v1, single-process friendly) ───────────────
def _load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"doc_versions": {}, "global_version": 1}


def _save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2))


def get_doc_version(doc_scope: str) -> int:
    state = _load_state()
    if doc_scope == "global":
        return int(state.get("global_version", 1))
    return int(state.get("doc_versions", {}).get(doc_scope, 1))


def bump_doc_version(doc_id: str) -> int:
    """Call on every successful ingest/re-ingest for that doc."""
    state = _load_state()
    versions = state.setdefault("doc_versions", {})
    versions[doc_id] = int(versions.get(doc_id, 1)) + 1
    # Global answers may depend on any doc → bump global generation too
    state["global_version"] = int(state.get("global_version", 1)) + 1
    _save_state(state)
    return versions[doc_id]


# ── singletons ──────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_embedder():
    print("⏳ Loading embedding model...")
    return SentenceTransformer("all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def get_llm_client():
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )


@lru_cache(maxsize=1)
def get_chroma():
    return PersistentClient(path="./chroma_db")


def get_docs_collection():
    return get_chroma().get_or_create_collection("pdf_knowledge_base")


def get_cache_collection():
    return get_chroma().get_or_create_collection("query_cache")


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_embedder()
    get_llm_client()
    get_docs_collection()
    get_cache_collection()
    if not STATE_PATH.exists():
        _save_state({"doc_versions": {}, "global_version": 1})
    print("🚀 App Ready!")
    yield


app = FastAPI(title="RAG API — Final Learning Baseline", lifespan=lifespan)


# ── helpers ─────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def process_and_embed_pdf(file_bytes: bytes, filename: str, doc_id: str):
    print(f"⚙️ Ingesting '{filename}' (doc_id={doc_id})...")
    import io

    reader = PdfReader(io.BytesIO(file_bytes))
    text = "".join((p.extract_text() or "") for p in reader.pages)
    if not text.strip():
        print(f"❌ No text extracted from {filename}")
        return

    chunks = chunk_text(text)
    embedder = get_embedder()
    embeddings = embedder.encode(chunks)

    metadatas = [
        {"doc_id": doc_id, "filename": filename, "chunk_index": i}
        for i in range(len(chunks))
    ]
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]

    get_docs_collection().upsert(
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        ids=ids,
    )

    # Invalidate semantic cache scopes affected by this doc
    new_version = bump_doc_version(doc_id)
    print(f"✅ Ingested {len(chunks)} chunks. doc_version[{doc_id}]={new_version}")


def scope_from_doc_id(doc_id: Optional[str]) -> str:
    return doc_id if doc_id else "global"


def try_semantic_cache(question: str, q_embedding: list, doc_scope: str):
    """
    Returns (answer, cache_meta) on valid hit, else None.
    Validity = similarity + same scope + version match.
    """
    cache = get_cache_collection()
    if cache.count() == 0:
        return None

    current_version = get_doc_version(doc_scope)

    results = cache.query(
        query_embeddings=q_embedding,
        n_results=1,
        where={"doc_scope": doc_scope},
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"][0]:
        return None

    # Chroma returns distance; for default L2 this isn't cosine.
    # We stored normalized embeddings via sentence-transformers;
    # use metadata threshold path via re-check with cosine if needed.
    # Practical approach: also store nothing else; use distance as ranker
    # and verify with metadata version. For cosine threshold, compute manually.
    cached_answer = results["metadatas"][0][0].get("answer")
    meta = results["metadatas"][0][0]
    cached_q = results["documents"][0][0]

    if int(meta.get("doc_version", -1)) != current_version:
        return None  # stale due to ingest/update

    # Cosine similarity re-check between query and cached question text
    embedder = get_embedder()
    cached_q_emb = embedder.encode([cached_q])[0]
    import numpy as np

    q = np.array(q_embedding[0], dtype=float)
    c = np.array(cached_q_emb, dtype=float)
    sim = float(np.dot(q, c) / (np.linalg.norm(q) * np.linalg.norm(c) + 1e-12))

    if sim < CACHE_SIMILARITY_THRESHOLD:
        return None

    return cached_answer, {
        "similarity": round(sim, 4),
        "cached_question": cached_q,
        "doc_scope": doc_scope,
        "doc_version": current_version,
    }


def write_semantic_cache(
    question: str,
    q_embedding: list,
    answer: str,
    doc_scope: str,
):
    cache = get_cache_collection()
    doc_version = get_doc_version(doc_scope)
    cache_id = str(uuid.uuid4())
    cache.upsert(
        ids=[cache_id],
        documents=[question],
        embeddings=q_embedding,
        metadatas=[
            {
                "answer": answer,
                "doc_scope": doc_scope,
                "doc_version": doc_version,
            }
        ],
    )


# ── endpoints ───────────────────────────────────────────────────────────
@app.post("/upload-pdf/")
async def upload_pdf(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed.")

    file_bytes = await file.read()
    doc_id = str(uuid.uuid4())[:8]
    background_tasks.add_task(process_and_embed_pdf, file_bytes, file.filename, doc_id)

    return {
        "message": "Upload accepted. Ingestion running in background.",
        "doc_id": doc_id,
        "filename": file.filename,
    }


@app.delete("/cache/")
async def clear_cache(doc_id: Optional[str] = None):
    """
    Admin/manual invalidation.
    - doc_id provided: bump that doc version (+ global), old cache becomes version-miss
    - no doc_id: bump global version only (forces global cache miss)
    Note: we invalidate via versioning rather than expensive full deletes by default.
    """
    state = _load_state()
    if doc_id:
        v = bump_doc_version(doc_id)
        return {"cleared_scope": doc_id, "new_doc_version": v, "method": "version_bump"}
    state["global_version"] = int(state.get("global_version", 1)) + 1
    _save_state(state)
    return {
        "cleared_scope": "global",
        "new_global_version": state["global_version"],
        "method": "version_bump",
    }


@app.post("/query/")
async def query_rag(question: str, doc_id: Optional[str] = None):
    total_start = time.perf_counter()
    doc_scope = scope_from_doc_id(doc_id)

    docs = get_docs_collection()
    if docs.count() == 0:
        raise HTTPException(status_code=400, detail="Database empty. Upload a PDF first.")

    embedder = get_embedder()

    # 1) embed query
    t0 = time.perf_counter()
    q_embedding = embedder.encode([question]).tolist()
    embedding_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 2) semantic cache check
    t_cache = time.perf_counter()
    cache_hit = try_semantic_cache(question, q_embedding, doc_scope)
    cache_ms = round((time.perf_counter() - t_cache) * 1000, 2)

    if cache_hit is not None:
        answer, cache_meta = cache_hit
        total_ms = round((time.perf_counter() - total_start) * 1000, 2)
        return {
            "question": question,
            "doc_id_filter": doc_id,
            "doc_scope": doc_scope,
            "cache_hit": True,
            "answer": answer,
            "cache_meta": cache_meta,
            "model_used": None,
            "sources_used": [],
            "latency_breakdown": {
                "embedding_time_ms": embedding_ms,
                "cache_lookup_time_ms": cache_ms,
                "vector_search_time_ms": 0.0,
                "llm_generation_time_ms": 0.0,
                "total_request_time_ms": total_ms,
                "llm_percentage_of_total": "0%",
            },
        }

    # 3) vector search over documents
    where_filter = {"doc_id": doc_id} if doc_id else None
    t1 = time.perf_counter()
    results = docs.query(
        query_embeddings=q_embedding,
        n_results=3,
        where=where_filter,
    )
    retrieval_ms = round((time.perf_counter() - t1) * 1000, 2)

    if not results["documents"][0]:
        return {"answer": "No relevant context found.", "cache_hit": False}

    context = "\n---\n".join(results["documents"][0])
    system_prompt = (
        "You are an enterprise assistant. Answer using ONLY the context below. "
        "If the answer is not in the context, say "
        "'I cannot find the answer in the provided documents.'"
    )
    user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"

    # 4) LLM
    client = get_llm_client()
    t2 = time.perf_counter()
    response = client.chat.completions.create(
        model=OPENROUTER_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    llm_ms = round((time.perf_counter() - t2) * 1000, 2)
    answer = response.choices[0].message.content

    # 5) write cache for this scope/version
    write_semantic_cache(question, q_embedding, answer, doc_scope)

    total_ms = round((time.perf_counter() - total_start) * 1000, 2)
    return {
        "question": question,
        "doc_id_filter": doc_id,
        "doc_scope": doc_scope,
        "cache_hit": False,
        "answer": answer,
        "model_used": OPENROUTER_MODEL_NAME,
        "sources_used": results["documents"][0],
        "latency_breakdown": {
            "embedding_time_ms": embedding_ms,
            "cache_lookup_time_ms": cache_ms,
            "vector_search_time_ms": retrieval_ms,
            "llm_generation_time_ms": llm_ms,
            "total_request_time_ms": total_ms,
            "llm_percentage_of_total": f"{round((llm_ms / total_ms) * 100, 1)}%",
        },
    }