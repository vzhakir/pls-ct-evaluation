"""src/api/app.py — Factory aplikasi FastAPI terpadu PLS-CT Integrated."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api.container import AppContainer
from src.api.routes import prompt_engineering, rag, rl, tutor


def create_app(container: Optional[AppContainer] = None) -> FastAPI:
    app_container = container or AppContainer.build()

    app = FastAPI(
        title="PLS-CT Integrated — Personalized Learning System",
        description=(
            "Aplikasi terpadu CSIPBLLM yang mengintegrasikan Retrieval-Augmented Generation (RAG), "
            "Prompt Engineering (Adaptive, Zero-Shot, Few-Shot, Chain-of-Thought), dan "
            "Reinforcement Learning (Contextual Bandit Pedagogy Selector)."
        ),
        version="3.0.0",
    )
    app.state.container = app_container

    frontend_dir = app_container.settings.frontend_dir
    if frontend_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    app.include_router(tutor.router)
    app.include_router(rag.router)
    app.include_router(prompt_engineering.router)
    app.include_router(rl.router)

    @app.get("/health", summary="Status kesehatan sistem terpadu", tags=["Sistem"])
    def health_check():
        c: AppContainer = app.state.container
        return {
            "status": "ok",
            "version": "3.0.0",
            "modules": {
                "rag": c.rag_service.status(),
                "rl": c.rl_registry.global_stats(),
                "prompt_engineering": ["adaptive", "zero-shot", "few-shot", "cot"],
            },
        }

    return app


app = create_app()
