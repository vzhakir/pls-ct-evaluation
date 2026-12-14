"""
src/evaluation/pe_evaluator.py — Suite Evaluasi Prompt Engineering Terpadu.

Diadaptasi dari pls-pe/test.py dengan integrasi ke:
- src.services.prompt_service (zero-shot, few-shot, cot, loader soal)
- src.services.rag_service (mode --direct-rag tanpa perlu HTTP server)
- endpoint HTTP POST /retrieve (mode kompatibel penuh dengan pls-pe)
- src.services.llm_service (OpenAI-compatible client untuk Ollama/OpenRouter/ChatAnywhere)
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from config.settings import get_settings
from src.core.io_utils import safe_name, write_json
from src.services.llm_service import DEFAULT_PE_SYSTEM_PROMPT, LLMService
from src.services.prompt_service import (
    build_pe_prompt,
    load_fewshot_examples,
    load_questions,
    parse_strategies,
)
from src.services.rag_service import RAGService


def retrieve_context_http(
    retrieval_base_url: str,
    question: str,
    cognitive: str,
    k: int,
    timeout: int,
) -> Dict[str, Any]:
    url = retrieval_base_url.rstrip("/") + "/retrieve"
    resp = requests.post(
        url,
        json={"query": question, "cognitive": cognitive, "k": k},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()

    chunks = data.get("chunks") or []
    parts = []
    for idx, chunk in enumerate(chunks, start=1):
        text = str(chunk.get("text", "")).strip()
        source = str(chunk.get("source", f"sumber_{idx}")).strip()
        score = chunk.get("score", "")
        if text:
            parts.append(f"[Konteks {idx} | sumber: {source} | skor: {score}]\n{text}")

    context = "\n\n".join(parts).strip() or "Konteks retrieval belum tersedia."
    return {"context": context, "raw": data}


def retrieve_context_direct(
    rag_service: RAGService,
    question: str,
    cognitive: str,
    k: int,
) -> Dict[str, Any]:
    chunks = rag_service.retrieve_relevant_chunks(question, cognitive, k=k)
    context = rag_service.format_context(chunks, include_score=True)
    raw = {
        "query": question,
        "cognitive": cognitive,
        "k": k,
        "count": len(chunks),
        "chunks": [
            {"text": c["text"], "source": c["source"], "score": round(float(c["score"]), 6)}
            for c in chunks
        ],
    }
    return {"context": context, "raw": raw}


def run_pe_evaluation(
    *,
    model_name: str,
    questions_json: Optional[str | Path] = None,
    fewshot_json: Optional[str | Path] = None,
    start: int = 1,
    end: int = 30,
    strategies_arg: str = "all",
    retrieval_base_url: str = "http://127.0.0.1:8000",
    direct_rag: bool = False,
    cognitive: str = "1PAR",
    top_k: int = 4,
    retrieval_timeout: int = 120,
    provider: str = "ollama",
    llm_base_url: Optional[str] = None,
    api_key: str = "",
    llm_timeout: int = 300,
    temperature: float = 0.1,
    max_tokens: int = 0,
    output_root: Optional[str | Path] = None,
    sleep_seconds: float = 0.5,
    skip_existing: bool = False,
    save_prompts: bool = False,
    save_json: bool = False,
    init_folders_only: bool = False,
    rag_service: Optional[RAGService] = None,
    llm_service: Optional[LLMService] = None,
) -> Dict[str, Any]:
    settings = get_settings()
    q_path = Path(questions_json) if questions_json else (settings.datasets_dir / "soal_ct.json")
    out_root = Path(output_root) if output_root else settings.pe_eval_dir

    strategies = parse_strategies(strategies_arg)
    questions = load_questions(q_path, start, end)
    fewshot_examples = load_fewshot_examples(fewshot_json or None)

    resolved_key = api_key
    if not resolved_key:
        if provider == "openrouter":
            resolved_key = os.getenv("OPENROUTER_API_KEY", settings.or_api_key)
        elif provider == "chatanywhere":
            resolved_key = os.getenv("OPENAI_API_KEY", settings.ca_api_key)
        elif provider == "ollama":
            resolved_key = "ollama"

    if not init_folders_only and not resolved_key:
        raise ValueError(
            "API key kosong. Isi --api-key atau set environment variable yang sesuai."
        )

    resolved_base_url = llm_base_url
    if not resolved_base_url:
        if provider == "openrouter":
            resolved_base_url = settings.or_api_base
        elif provider == "chatanywhere":
            resolved_base_url = settings.ca_api_base
        else:
            resolved_base_url = settings.ollama_base

    model_safe = safe_name(model_name)
    out_root.mkdir(parents=True, exist_ok=True)

    run_config = {
        "timestamp": datetime.now().isoformat(),
        "questions_json": str(q_path),
        "fewshot_json": str(fewshot_json) if fewshot_json else None,
        "strategies": strategies,
        "retrieval_mode": "direct_rag" if direct_rag else "http_api",
        "retrieval_base_url": None if direct_rag else retrieval_base_url,
        "cognitive": cognitive,
        "top_k": top_k,
        "provider": provider,
        "llm_base_url": resolved_base_url,
        "model_name": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens if max_tokens > 0 else None,
        "total_questions": len(questions),
    }
    write_json(out_root / f"run_config_{model_safe}.json", run_config)

    prepared_dirs: Dict[str, str] = {}
    for strategy_name in strategies:
        prepared_dir = out_root / "rag_on" / strategy_name / model_safe
        prepared_dir.mkdir(parents=True, exist_ok=True)
        prepared_dirs[strategy_name] = str(prepared_dir.resolve())

    readme_lines = [
        "Folder hasil evaluasi Prompt Engineering dengan konteks retrieval.",
        "",
        "Struktur: rag_on/<strategy>/<model>/",
        "Strategi:",
        *[f"- {s}: {p}" for s, p in prepared_dirs.items()],
    ]
    (out_root / "README_OUTPUT.txt").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    if init_folders_only:
        return {
            "status": "initialized_only",
            "run_config": run_config,
            "prepared_dirs": prepared_dirs,
            "result_count": 0,
        }

    active_llm = llm_service or LLMService(settings)
    active_rag = rag_service or (RAGService(settings=settings) if direct_rag else None)

    all_results: List[Dict[str, Any]] = []
    for strategy in strategies:
        strategy_dir = out_root / "rag_on" / strategy / model_safe
        strategy_dir.mkdir(parents=True, exist_ok=True)

        for item in questions:
            nomor = item["nomor"]
            soal = item["soal"]

            answer_file = strategy_dir / f"soal{nomor}_{model_safe}_{strategy}.txt"
            prompt_file = strategy_dir / f"soal{nomor}_{model_safe}_{strategy}_PROMPT.txt"
            meta_file = strategy_dir / f"soal{nomor}_{model_safe}_{strategy}.json"

            if skip_existing and answer_file.exists():
                continue

            try:
                if direct_rag and active_rag is not None:
                    retrieval = retrieve_context_direct(active_rag, soal, cognitive, top_k)
                else:
                    retrieval = retrieve_context_http(
                        retrieval_base_url, soal, cognitive, top_k, retrieval_timeout
                    )

                prompt = build_pe_prompt(
                    strategy=strategy,
                    question=soal,
                    context=retrieval["context"],
                    examples=fewshot_examples,
                )

                answer = active_llm.chat_completion_direct(
                    messages=[
                        {"role": "system", "content": DEFAULT_PE_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    provider=provider,
                    model_name=model_name,
                    base_url=resolved_base_url,
                    api_key=resolved_key,
                    temperature=temperature,
                    max_tokens=max_tokens if max_tokens > 0 else None,
                    timeout=llm_timeout,
                )

                answer_file.write_text(answer.strip() + "\n", encoding="utf-8")
                if save_prompts:
                    prompt_file.write_text(prompt, encoding="utf-8")

                record = {
                    "timestamp": datetime.now().isoformat(),
                    "model": model_name,
                    "model_safe": model_safe,
                    "strategy": strategy,
                    "rag": True,
                    "top_k": top_k,
                    "cognitive": cognitive,
                    "nomor": nomor,
                    "soal": soal,
                    "question_meta": item.get("meta", {}),
                    "answer_file": str(answer_file),
                    "prompt_file": str(prompt_file) if save_prompts else None,
                    "answer": answer if save_json else None,
                    "retrieval": retrieval["raw"],
                }
                if save_json:
                    write_json(meta_file, record)
                all_results.append(record)

                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
            except Exception as exc:
                error_file = strategy_dir / f"soal{nomor}_{model_safe}_{strategy}_ERROR.txt"
                error_file.write_text(str(exc), encoding="utf-8")

    summary_file = out_root / f"summary_{model_safe}.json"
    summary = {
        "run_config": run_config,
        "result_count": len(all_results),
        "results": all_results
        if save_json
        else [
            {k: v for k, v in r.items() if k not in {"answer", "retrieval"}}
            for r in all_results
        ],
    }
    write_json(summary_file, summary)
    return summary


def build_pe_arg_parser(parser: Optional[argparse.ArgumentParser] = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(
        description="Evaluasi Prompt Engineering (zero-shot, few-shot, CoT) dengan konteks RAG."
    )
    p.add_argument("--questions-json", default="")
    p.add_argument("--fewshot-json", default="")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=30)
    p.add_argument("--strategies", default="all")
    p.add_argument("--retrieval-base-url", default="http://127.0.0.1:8000")
    p.add_argument("--direct-rag", action="store_true", help="Gunakan RAGService internal tanpa server HTTP.")
    p.add_argument("--cognitive", default="1PAR")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--retrieval-timeout", type=int, default=120)
    p.add_argument("--provider", default="ollama", choices=["ollama", "openrouter", "chatanywhere", "custom"])
    p.add_argument("--llm-base-url", default="")
    p.add_argument("--api-key", default="")
    p.add_argument("--model-name", required=True)
    p.add_argument("--llm-timeout", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--output-root", default="")
    p.add_argument("--sleep", type=float, default=0.5)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--save-prompts", action="store_true")
    p.add_argument("--save-json", action="store_true")
    p.add_argument("--init-folders-only", action="store_true")
    return p
