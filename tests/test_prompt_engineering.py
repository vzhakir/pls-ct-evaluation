"""Pengujian unit untuk Prompt Engineering service & evaluator."""

from __future__ import annotations

from pathlib import Path

from config.settings import get_settings
from src.evaluation.pe_evaluator import run_pe_evaluation
from src.services.prompt_service import (
    DEFAULT_FEWSHOT_EXAMPLES,
    build_pe_prompt,
    load_questions,
    parse_strategies,
)


def test_parse_strategies():
    assert parse_strategies("all") == ["zero-shot", "few-shot", "cot"]
    assert parse_strategies("zero,chain-of-thought") == ["zero-shot", "cot"]


def test_load_soal_ct_dataset():
    settings = get_settings()
    questions = load_questions(settings.datasets_dir / "soal_ct.json", 1, 30)
    assert len(questions) == 30
    assert questions[0]["nomor"] == 1
    assert "AADP" in questions[0]["soal"]


def test_build_pe_prompts():
    ctx = "[GT_CT01.txt]\nDekomposisi memecah masalah besar menjadi sub-masalah."
    q = "Apa itu dekomposisi?"
    z = build_pe_prompt("zero-shot", q, ctx)
    f = build_pe_prompt("few-shot", q, ctx, DEFAULT_FEWSHOT_EXAMPLES)
    c = build_pe_prompt("cot", q, ctx)
    assert "KONTEKS RETRIEVAL" in z and q in z
    assert "CONTOH FEW-SHOT" in f and "Contoh 1" in f
    assert "1. Analisis singkat soal" in c and "3. Jawaban akhir" in c


def test_pe_eval_init_folders_only(tmp_path: Path):
    res = run_pe_evaluation(
        model_name="qwen/qwen3-32b",
        start=1,
        end=5,
        strategies_arg="all",
        output_root=tmp_path,
        init_folders_only=True,
    )
    assert res["status"] == "initialized_only"
    assert (tmp_path / "rag_on" / "zero-shot" / "qwen_qwen3-32b").is_dir()
    assert (tmp_path / "rag_on" / "few-shot" / "qwen_qwen3-32b").is_dir()
    assert (tmp_path / "rag_on" / "cot" / "qwen_qwen3-32b").is_dir()
