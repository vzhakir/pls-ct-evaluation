"""src/api/schemas.py — Pydantic models untuk seluruh endpoint PLS-CT Integrated."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from src.core.cognitive import DEFAULT_COGNITIVE_TYPE
from src.rl.agent import DEFAULT_CATEGORY, SEEDING_QUESTIONS


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Pertanyaan atau pesan mahasiswa")
    cognitive: str = Field(DEFAULT_COGNITIVE_TYPE, description="Kode tipe kognitif, misal '3TGR'")
    session_id: str = Field("default", description="Identifikasi sesi")
    prompt_strategy: Literal["adaptive", "zero-shot", "few-shot", "cot"] = Field(
        "adaptive",
        description="Strategi prompt: adaptive (tutor kognitif), zero-shot, few-shot, atau cot",
    )
    use_rl: bool = Field(
        False,
        description="Jika True, Learning Type dan level mastery dipilih secara adaptif oleh RLAgent",
    )
    category: str = Field(DEFAULT_CATEGORY, description="Kategori tantangan RL (SiKecil/Siaga/Penggalang/Penegak)")
    top_k: int = Field(4, ge=1, le=20, description="Jumlah chunk konteks RAG")


class EvalRequest(BaseModel):
    answer: str = Field(..., min_length=1, description="Jawaban mahasiswa")
    correct_answer: str = Field(..., description="Jawaban referensi / penjelasan tutor")
    active_question: str = Field("", description="Pertanyaan spesifik yang sedang dijawab")
    wrong_count: int = Field(0, ge=0, description="Jumlah percobaan salah sejauh ini")
    cognitive: str = Field(DEFAULT_COGNITIVE_TYPE, description="Kode tipe kognitif")
    session_id: str = Field("default", description="Identifikasi sesi")
    use_rl: bool = Field(False, description="Jika True, hasil evaluasi otomatis memperbarui RLAgent")
    t_answer_seconds: float = Field(60.0, ge=0.0, description="Durasi waktu jawab dalam detik untuk metrik engagement RL")
    category: str = Field(DEFAULT_CATEGORY, description="Kategori tantangan RL")


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Query untuk retrieval")
    cognitive: str = Field(DEFAULT_COGNITIVE_TYPE, description="Kode tipe kognitif")
    k: int = Field(4, ge=1, le=20, description="Jumlah chunk yang diambil")


class PEGenerateRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Soal Computational Thinking")
    strategy: Literal["zero-shot", "few-shot", "cot"] = Field("zero-shot", description="Strategi prompt engineering")
    use_rag: bool = Field(True, description="Sertakan konteks retrieval dari RAGService")
    cognitive: str = Field(DEFAULT_COGNITIVE_TYPE, description="Kode tipe kognitif")
    top_k: int = Field(4, ge=1, le=20, description="Jumlah chunk RAG")
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(None, ge=1)


class RLSessionCreateRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    category: str = Field(DEFAULT_CATEGORY)
    seeding_lt: Optional[str] = Field(None, description="Learning Type awal untuk fase seeding (misal PAR)")
    seeding_questions: int = Field(SEEDING_QUESTIONS, ge=0, le=100)


class RLSelectRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    category: str = Field(DEFAULT_CATEGORY)
    seeding_lt: Optional[str] = Field(None)


class RLRecordRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    learning_type: str = Field(..., description="Salah satu dari PAR, TAR, PAI, TAI, TGR, TGI, PGR, PGI")
    is_correct: bool
    n_attempt: int = Field(1, ge=1, le=5)
    t_answer_seconds: float = Field(60.0, ge=0.0)
    mastery_code: Optional[str] = Field(None)
    category: str = Field(DEFAULT_CATEGORY)


class RLSimulateRequest(BaseModel):
    profile: str = Field("pattern_lean", description="Nama profil di PROFILES")
    n_questions: int = Field(30, ge=5, le=200)
    seed: int = Field(42)
    category: str = Field(DEFAULT_CATEGORY)
    seeding_questions: int = Field(SEEDING_QUESTIONS, ge=0, le=50)
    seeding_lt: Optional[str] = Field(None)
