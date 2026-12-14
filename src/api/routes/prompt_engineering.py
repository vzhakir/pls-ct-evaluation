"""src/api/routes/prompt_engineering.py — Endpoint Prompt Engineering (zero-shot, few-shot, CoT)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.api.container import AppContainer
from src.api.schemas import PEGenerateRequest
from src.core.cognitive import DEFAULT_COGNITIVE_TYPE, is_valid_cognitive_type
from src.services.llm_service import DEFAULT_PE_SYSTEM_PROMPT
from src.services.prompt_service import (
    DEFAULT_FEWSHOT_EXAMPLES,
    PE_STRATEGIES,
    build_pe_prompt,
)

router = APIRouter(prefix="/pe", tags=["Prompt Engineering"])


def _container(request: Request) -> AppContainer:
    return request.app.state.container


@router.get("/strategies", summary="Daftar strategi Prompt Engineering & contoh few-shot default")
def list_pe_strategies():
    return {
        "strategies": list(PE_STRATEGIES),
        "default_fewshot_examples": DEFAULT_FEWSHOT_EXAMPLES,
    }


@router.post("/generate", summary="Jawab satu soal CT dengan strategi zero-shot / few-shot / CoT")
def generate_pe_answer(req: PEGenerateRequest, request: Request):
    c = _container(request)
    cognitive_code = req.cognitive.strip().upper()
    if not is_valid_cognitive_type(cognitive_code):
        cognitive_code = DEFAULT_COGNITIVE_TYPE

    chunks = (
        c.rag_service.retrieve_relevant_chunks(req.question, cognitive_code, k=req.top_k)
        if req.use_rag
        else []
    )
    context = (
        c.rag_service.format_context(chunks, include_score=True)
        if req.use_rag
        else "Konteks retrieval dinonaktifkan (mode No-RAG)."
    )

    prompt = build_pe_prompt(
        strategy=req.strategy,
        question=req.question,
        context=context,
        examples=DEFAULT_FEWSHOT_EXAMPLES,
    )
    answer, model_used = c.llm_service.query_with_meta(
        prompt,
        system_prompt=DEFAULT_PE_SYSTEM_PROMPT,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )
    return {
        "question": req.question,
        "strategy": req.strategy,
        "use_rag": req.use_rag,
        "cognitive": cognitive_code,
        "model_used": model_used,
        "answer": answer,
        "prompt": prompt,
        "retrieved_chunks": [
            {"source": ch["source"], "score": round(float(ch["score"]), 6)} for ch in chunks
        ],
    }
