"""src/api/routes/rag.py — Endpoint RAG Retrieval & Status Korpus."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.api.container import AppContainer
from src.api.schemas import RetrieveRequest
from src.core.cognitive import DEFAULT_COGNITIVE_TYPE, is_valid_cognitive_type

router = APIRouter(tags=["RAG"])


def _container(request: Request) -> AppContainer:
    return request.app.state.container


@router.post("/retrieve", summary="Ambil chunk RAG dari FAISS/NumPy untuk query tertentu")
def retrieve_endpoint(req: RetrieveRequest, request: Request):
    c = _container(request)
    cognitive_code = req.cognitive.strip().upper()
    if not is_valid_cognitive_type(cognitive_code):
        cognitive_code = DEFAULT_COGNITIVE_TYPE

    chunks = c.rag_service.retrieve_relevant_chunks(req.query, cognitive_code, k=req.k)
    return {
        "query": req.query,
        "cognitive": cognitive_code,
        "k": req.k,
        "count": len(chunks),
        "chunks": [
            {"text": ch["text"], "source": ch["source"], "score": round(float(ch["score"]), 6)}
            for ch in chunks
        ],
    }


@router.get("/rag/status", summary="Status korpus materi dan indeks vektor RAG")
def rag_status(request: Request):
    return _container(request).rag_service.status()
