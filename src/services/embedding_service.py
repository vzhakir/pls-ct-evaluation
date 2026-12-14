"""
src/services/embedding_service.py — Layanan Embedding Terpusat dengan Cache.

Menyatukan GPTEmbeddings dari pls-rag/api.py dan cache embedding dari pls-rag/rag.py.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from config.settings import Settings, get_settings
from src.services.llm_service import LLMService


class EmbeddingService:
    """Menghasilkan vektor embedding via ChatAnywhere atau Ollama dengan in-memory cache."""

    def __init__(
        self,
        llm_service: Optional[LLMService] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        self.llm_service = llm_service or LLMService(self.settings)
        self._cache: Dict[str, List[float]] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def embed_query(self, text: str, use_cache: bool = True) -> List[float]:
        truncated = (text or "")[: self.settings.embed_max_chars]
        if use_cache and truncated in self._cache:
            return self._cache[truncated]

        if self.llm_service.is_chatanywhere_available() and self.llm_service.client_ca is not None:
            active_client = self.llm_service.client_ca
            active_model = "text-embedding-3-small"
        else:
            active_client = self.llm_service.client_ollama
            active_model = self.settings.embedding_model_name

        try:
            resp = active_client.embeddings.create(model=active_model, input=truncated)
            vec = list(resp.data[0].embedding)
            if use_cache:
                self._cache[truncated] = vec
            return vec
        except Exception as exc:
            print(f"[Embedding Error] Gagal menggunakan {active_model}: {exc}")
            dim = 1536 if "text-embedding" in active_model else 1024
            return [0.0] * dim

    def embed_normalized(self, text: str, use_cache: bool = True) -> np.ndarray:
        vec = np.array(self.embed_query(text, use_cache=use_cache), dtype="float32")
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec
