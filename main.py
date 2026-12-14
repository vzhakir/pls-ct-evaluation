#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
main.py — Single Entry Point PLS-CT Integrated.

Menyatukan seluruh operasional dari pls-rag, pls-pe, dan pls-rl dalam satu CLI:
  py main.py serve     -> Jalankan Unified Web UI & FastAPI Backend
  py main.py check     -> Validasi struktur data, korpus materi, dan konfigurasi
  py main.py eval-rl   -> Jalankan simulasi & evaluasi RL (KT-AUC, RD, OPE-DR)
  py main.py eval-pe   -> Jalankan evaluasi Prompt Engineering (zero-shot, few-shot, CoT)
  py main.py eval-rag  -> Jalankan suite evaluasi RAG v6 (RAGAS, SelfCheckGPT, MT-Bench)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Pastikan root proyek ada di sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    host = args.host or settings.host
    port = args.port or settings.port

    print("=" * 64)
    print("  PLS-CT Integrated — Unified Server (RAG + PE + RL)")
    print("=" * 64)
    print(f"  URL       : http://{host}:{port}")
    print(f"  API Docs  : http://{host}:{port}/docs")
    print(f"  Test Mode : {'AKTIF (Ollama lokal)' if settings.test_mode else 'NON-AKTIF (Hybrid)'}")
    print(f"  Materials : {settings.materials_dir}")
    print("=" * 64)

    uvicorn.run("src.api.app:app", host=host, port=port, reload=args.reload)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    del args
    from src.evaluation.rag_evaluator import load_rag_test_cases
    from src.rl.simulator import PROFILES
    from src.services.llm_service import LLMService
    from src.services.prompt_service import load_questions
    from src.services.rag_service import RAGService

    settings = get_settings()
    rag = RAGService(settings=settings)
    llm = LLMService(settings=settings)

    rag_status = rag.status()
    pe_questions = load_questions(settings.datasets_dir / "soal_ct.json", 1, 30)
    rag_cases = load_rag_test_cases(settings.datasets_dir / "rag_test_cases.py")

    report = {
        "status": "ok",
        "project_root": str(settings.project_root),
        "llm_mode": llm.detect_active_mode(),
        "rag_corpus": rag_status,
        "datasets": {
            "pe_questions": len(pe_questions),
            "rag_test_cases": len(rag_cases),
        },
        "rl": {
            "available_profiles": len(PROFILES),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_eval_rl(args: argparse.Namespace) -> int:
    from src.evaluation.rl_evaluator import run_rl_benchmark

    profiles = args.profiles if args.profiles else None
    seeds = args.seeds if args.seeds else None
    result = run_rl_benchmark(
        profiles=profiles,
        seeds=seeds,
        n_questions=args.questions,
        category=args.category,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        smoke=args.smoke,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_eval_pe(args: argparse.Namespace) -> int:
    from src.evaluation.pe_evaluator import run_pe_evaluation

    result = run_pe_evaluation(
        model_name=args.model_name,
        questions_json=args.questions_json or None,
        fewshot_json=args.fewshot_json or None,
        start=args.start,
        end=args.end,
        strategies_arg=args.strategies,
        retrieval_base_url=args.retrieval_base_url,
        direct_rag=args.direct_rag,
        cognitive=args.cognitive,
        top_k=args.top_k,
        retrieval_timeout=args.retrieval_timeout,
        provider=args.provider,
        llm_base_url=args.llm_base_url or None,
        api_key=args.api_key,
        llm_timeout=args.llm_timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        output_root=args.output_root or None,
        sleep_seconds=args.sleep,
        skip_existing=args.skip_existing,
        save_prompts=args.save_prompts,
        save_json=args.save_json,
        init_folders_only=args.init_folders_only,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_eval_rag(args: argparse.Namespace) -> int:
    from src.evaluation.rag_evaluator import RAGEvaluator

    evaluator = RAGEvaluator(
        base_url=args.base_url or None,
        test_cases_path=args.test_cases or None,
        output_dir=args.output_dir or None,
        top_k=args.top_k,
    )
    if args.auto_batches:
        outputs = []
        for start_i, end_i in [(1, 25), (26, 50), (51, 75)]:
            outputs.append(
                evaluator.run_batch(
                    batch_start=start_i,
                    batch_end=end_i,
                    run_norag=args.run_norag,
                )
            )
            evaluator.embedding_service.clear_cache()
        print(json.dumps({"batches": outputs}, indent=2, ensure_ascii=False))
    else:
        res = evaluator.run_batch(
            batch_start=args.batch_start,
            batch_end=args.batch_end,
            run_norag=args.run_norag,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="PLS-CT Integrated — Unified CLI (RAG + Prompt Engineering + RL)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Jalankan server Web UI & REST API FastAPI")
    p_serve.add_argument("--host", default="")
    p_serve.add_argument("--port", type=int, default=0)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    # check
    p_check = sub.add_parser("check", help="Validasi korpus, dataset, dan konfigurasi")
    p_check.set_defaults(func=cmd_check)

    # eval-rl
    p_rl = sub.add_parser("eval-rl", help="Jalankan simulasi & evaluasi RL (KT-AUC, RD, OPE-DR)")
    p_rl.add_argument("--smoke", action="store_true", help="Smoke test cepat (1 profil, 20 soal)")
    p_rl.add_argument("--profiles", nargs="*", default=None)
    p_rl.add_argument("--seeds", nargs="*", type=int, default=None)
    p_rl.add_argument("--questions", type=int, default=50)
    p_rl.add_argument("--category", default="Penggalang")
    p_rl.add_argument("--output-dir", default="")
    p_rl.set_defaults(func=cmd_eval_rl)

    # eval-pe
    p_pe = sub.add_parser("eval-pe", help="Jalankan evaluasi Prompt Engineering (zero-shot, few-shot, CoT)")
    from src.evaluation.pe_evaluator import build_pe_arg_parser

    build_pe_arg_parser(p_pe)
    p_pe.set_defaults(func=cmd_eval_pe)

    # eval-rag
    p_rag = sub.add_parser("eval-rag", help="Jalankan suite evaluasi RAG v6")
    p_rag.add_argument("--base-url", default="")
    p_rag.add_argument("--test-cases", default="")
    p_rag.add_argument("--output-dir", default="")
    p_rag.add_argument("--top-k", type=int, default=6)
    p_rag.add_argument("--batch-start", type=int, default=1)
    p_rag.add_argument("--batch-end", type=int, default=25)
    p_rag.add_argument("--auto-batches", action="store_true")
    p_rag.add_argument("--run-norag", action="store_true")
    p_rag.set_defaults(func=cmd_eval_rag)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
