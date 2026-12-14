"""src/api/container.py — Dependency container terpusat untuk aplikasi FastAPI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.settings import Settings, get_settings
from src.rl.agent import SessionRegistry
from src.services.embedding_service import EmbeddingService
from src.services.llm_service import LLMService
from src.services.rag_service import RAGService
from src.services.session_service import SessionService


@dataclass
class AppContainer:
    settings: Settings
    llm_service: LLMService
    embedding_service: EmbeddingService
    rag_service: RAGService
    session_service: SessionService
    rl_registry: SessionRegistry

    @classmethod
    def build(
        cls,
        *,
        settings: Optional[Settings] = None,
        llm_service: Optional[LLMService] = None,
        embedding_service: Optional[EmbeddingService] = None,
        rag_service: Optional[RAGService] = None,
        session_service: Optional[SessionService] = None,
        rl_registry: Optional[SessionRegistry] = None,
    ) -> "AppContainer":
        cfg = settings or get_settings()
        llm = llm_service or LLMService(settings=cfg)
        emb = embedding_service or EmbeddingService(llm_service=llm, settings=cfg)
        rag = rag_service or RAGService(embedding_service=emb, settings=cfg)
        sess = session_service or SessionService(settings=cfg)
        rl_reg = rl_registry or SessionRegistry(log_dir=str(cfg.rl_eval_dir))
        return cls(
            settings=cfg,
            llm_service=llm,
            embedding_service=emb,
            rag_service=rag,
            session_service=sess,
            rl_registry=rl_reg,
        )
