"""Pengujian unit untuk RAGService dan metrik RAG Evaluator v6."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

import numpy as np

from config.settings import get_settings
from src.evaluation.rag_evaluator import (
    chunk_relevance_score,
    compute_aggregate_metrics,
    cosine_similarity,
    coverage_score,
    load_rag_test_cases,
    mean_similarity,
    precision_at_k,
    recall_at_k,
    source_diversity,
)
from src.services.rag_service import RAGService


class DeterministicFakeEmbeddingService:
    """Embedding deterministik berbasis bag-of-words hash untuk pengujian offline."""

    DIM = 64

    def embed_query(self, text: str, use_cache: bool = True) -> List[float]:
        del use_cache
        vec = np.zeros(self.DIM, dtype="float32")
        for token in (text or "").lower().split():
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            vec[h % self.DIM] += 1.0
        return vec.tolist()

    def embed_normalized(self, text: str, use_cache: bool = True) -> np.ndarray:
        vec = np.array(self.embed_query(text, use_cache=use_cache), dtype="float32")
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


def test_unified_materials_corpus_counts():
    settings = get_settings()
    rag = RAGService(embedding_service=DeterministicFakeEmbeddingService(), settings=settings)
    st = rag.status()
    assert st["total_files"] == 106
    assert st["cognitive_profile_files"] == 48
    assert st["content_material_files"] == 58


def test_rag_profile_and_retrieval_separation(tmp_path: Path):
    (tmp_path / "1PAR.txt").write_text("Profil kognitif Praktis Analitis Relasional level 1.", encoding="utf-8")
    (tmp_path / "materi_ct.md").write_text(
        "Dekomposisi memecah masalah kompleks menjadi bagian kecil. Bubble Sort mengurutkan array.",
        encoding="utf-8",
    )
    (tmp_path / "materi_struktur.txt").write_text(
        "Stack menggunakan prinsip LIFO untuk fitur undo pada editor teks.",
        encoding="utf-8",
    )

    rag = RAGService(embedding_service=DeterministicFakeEmbeddingService(), materials_dir=tmp_path)
    profile = rag.load_cognitive_profile("1PAR")
    assert "Praktis Analitis Relasional" in profile

    hits = rag.retrieve_relevant_chunks("Stack prinsip LIFO undo", "1PAR", k=2)
    assert len(hits) >= 1
    # Pastikan file profil kognitif (1PAR.txt) tidak ikut masuk ke hasil RAG konten
    assert all(h["source"] != "1PAR.txt" for h in hits)
    assert hits[0]["source"] == "materi_struktur.txt"


def test_rag_test_cases_and_metrics():
    cases = load_rag_test_cases()
    assert len(cases) == 75
    assert cases[0]["session_id"] == "eval-001"

    scores = [0.85, 0.62, 0.45, 0.20]
    assert precision_at_k(scores, k=4, threshold=0.30) == 0.75
    assert recall_at_k(scores, total_relevant=3, k=4, threshold=0.30) == 1.0
    assert round(mean_similarity(scores), 4) == 0.53
    assert coverage_score(scores, threshold=0.50) == 0.5
    assert chunk_relevance_score(scores) > mean_similarity(scores)
    assert source_diversity(["a.txt", "b.txt", "a.txt", "c.txt"]) == 0.75
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0

    agg = compute_aggregate_metrics(
        [
            {
                "retrieval": {
                    "precision_at_k": 0.75,
                    "recall_at_k": 1.0,
                    "mean_similarity": 0.65,
                    "coverage": 0.5,
                    "source_diversity": 0.75,
                    "chunk_relevance": 0.7,
                },
                "faithfulness": {"faithfulness_score": 0.9},
                "hallucination": {"hallucination_risk": 0.1},
                "answer_correct": True,
                "answer_quality_score": 0.88,
            }
        ]
    )
    assert agg["retrieval"]["avg_precision_at_k"] == 0.75
    assert agg["generation"]["avg_faithfulness"] == 0.9
    assert agg["answer_quality"]["accuracy"] == 1.0
