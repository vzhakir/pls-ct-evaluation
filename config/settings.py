"""
config/settings.py — Konfigurasi Terpusat PLS-CT Integrated.

Menggabungkan seluruh parameter konfigurasi dari pls-rag, pls-pe, dan pls-rl
ke dalam satu objek Settings yang dapat dikonfigurasi melalui file .env
atau environment variable tanpa melakukan network call pada saat import.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Muat .env di root proyek (jika ada)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass
class Settings:
    # Direktori Proyek
    project_root: Path = PROJECT_ROOT
    frontend_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "frontend")
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    materials_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "materials")
    datasets_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "datasets")
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    history_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "history_logs")
    rag_eval_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "rag_eval")
    pe_eval_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "pe_eval")
    rl_eval_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "rl_eval")

    # Server
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))
    test_mode: bool = field(default_factory=lambda: _env_bool("TEST_MODE", False))

    # OpenRouter
    or_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip())
    or_api_base: str = field(default_factory=lambda: os.getenv("OR_API_BASE", "https://openrouter.ai/api/v1").strip())
    or_model: str = field(
        default_factory=lambda: os.getenv("OR_MODEL", "mistralai/mistral-small-3.2-24b-instruct").strip()
    )
    judge_model_or: str = field(
        default_factory=lambda: os.getenv("JUDGE_MODEL_OR", "openai/gpt-4o-mini").strip()
    )

    # ChatAnywhere / OpenAI-compatible
    ca_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    ca_api_base: str = field(default_factory=lambda: os.getenv("CA_API_BASE", "https://api.chatanywhere.tech/v1").strip())
    ca_model: str = field(default_factory=lambda: os.getenv("CA_MODEL", "gpt-3.5-turbo").strip())

    # Ollama Lokal
    ollama_base: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE", "http://localhost:11434/v1").strip())
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip())
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "qwen3-embedding:0.6b").strip()
    )

    # RAG
    rag_top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 4))
    rag_chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 800))
    rag_chunk_max_chars: int = field(default_factory=lambda: _env_int("RAG_CHUNK_MAX_CHARS", 1000))
    embed_max_chars: int = field(default_factory=lambda: _env_int("EMBED_MAX_CHARS", 1500))
    max_history_chars: int = field(default_factory=lambda: _env_int("MAX_HISTORY_CHARS", 1200))

    # RL
    rl_default_category: str = field(default_factory=lambda: os.getenv("RL_DEFAULT_CATEGORY", "Penggalang").strip())
    rl_seeding_questions: int = field(default_factory=lambda: _env_int("RL_SEEDING_QUESTIONS", 10))
    rl_epsilon_init: float = field(default_factory=lambda: _env_float("RL_EPSILON_INIT", 0.30))
    rl_epsilon_min: float = field(default_factory=lambda: _env_float("RL_EPSILON_MIN", 0.05))
    rl_epsilon_decay: float = field(default_factory=lambda: _env_float("RL_EPSILON_DECAY", 0.98))
    rl_learning_rate: float = field(default_factory=lambda: _env_float("RL_LEARNING_RATE", 0.05))
    rl_mlr_refit_every: int = field(default_factory=lambda: _env_int("RL_MLR_REFIT_EVERY", 10))

    # Evaluasi RAG
    selfcheck_n_samples: int = field(default_factory=lambda: _env_int("SELFCHECK_N_SAMPLES", 3))
    selfcheck_temperature: float = field(default_factory=lambda: _env_float("SELFCHECK_TEMPERATURE", 1.0))
    ragas_max_claims: int = field(default_factory=lambda: _env_int("RAGAS_MAX_CLAIMS", 8))
    ragas_context_max_chars: int = field(default_factory=lambda: _env_int("RAGAS_CONTEXT_MAX_CHARS", 4000))
    mtbench_context_max_chars: int = field(default_factory=lambda: _env_int("MTBENCH_CONTEXT_MAX_CHARS", 4000))
    mtbench_temperature: float = field(default_factory=lambda: _env_float("MTBENCH_TEMPERATURE", 0.0))

    def ensure_output_dirs(self) -> None:
        for directory in (
            self.outputs_dir,
            self.history_dir,
            self.rag_eval_dir,
            self.pe_eval_dir,
            self.rl_eval_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_output_dirs()
    return settings
