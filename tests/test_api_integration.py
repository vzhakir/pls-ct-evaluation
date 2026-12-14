"""Pengujian integrasi end-to-end seluruh endpoint FastAPI PLS-CT Integrated."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from fastapi.testclient import TestClient

from config.settings import Settings
from src.api.app import create_app
from src.api.container import AppContainer
from src.rl.agent import SessionRegistry
from src.services.rag_service import RAGService
from src.services.session_service import SessionService


class FakeEmbeddingService:
    DIM = 32

    def embed_query(self, text: str, use_cache: bool = True) -> List[float]:
        del use_cache
        vec = np.zeros(self.DIM, dtype="float32")
        for tok in (text or "").lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.DIM] += 1.0
        return vec.tolist()

    def embed_normalized(self, text: str, use_cache: bool = True) -> np.ndarray:
        vec = np.array(self.embed_query(text), dtype="float32")
        n = float(np.linalg.norm(vec))
        return vec / n if n > 0 else vec


class FakeLLMService:
    def query_with_meta(self, prompt: str, **kwargs) -> Tuple[str, str]:
        del kwargs
        if "TUGAS PENILAIAN:" in prompt:
            if "BENAR_KEY" in prompt:
                return "Jawaban tepat.\nHASIL: BENAR", "fake-llm"
            return "Jawaban masih keliru.\nHASIL: SALAH", "fake-llm"
        if "CONTOH FEW-SHOT:" in prompt:
            return "Respons Few-Shot berbasis RAG.", "fake-llm"
        if "1. Analisis singkat soal" in prompt:
            return "1. Analisis\n2. Langkah\n3. Jawaban akhir CoT.", "fake-llm"
        return "Penjelasan tutor adaptif dengan rumus \\(O(n \\log n)\\).", "fake-llm"

    def query(self, prompt: str, **kwargs) -> str:
        if "studi kasus teknikal singkat" in prompt:
            return "Diberikan array [5, 2, 8], elemen mana yang ditukar pertama kali pada Bubble Sort?"
        text, _ = self.query_with_meta(prompt, **kwargs)
        return text


def _build_test_client(tmp_path: Path) -> TestClient:
    mat_dir = tmp_path / "materials"
    mat_dir.mkdir()
    (mat_dir / "1PAR.txt").write_text("Gaya praktis analitis relasional level 1.", encoding="utf-8")
    (mat_dir / "ct_core.txt").write_text(
        "Dekomposisi memecah masalah besar menjadi sub-masalah kecil. Bubble Sort membandingkan elemen bersebelahan.",
        encoding="utf-8",
    )

    settings = Settings()
    emb = FakeEmbeddingService()
    llm = FakeLLMService()
    rag = RAGService(embedding_service=emb, settings=settings, materials_dir=mat_dir)
    sess = SessionService(settings=settings, history_dir=tmp_path / "history")
    rl_reg = SessionRegistry(log_dir=str(tmp_path / "rl"))

    container = AppContainer(
        settings=settings,
        llm_service=llm,  # type: ignore[arg-type]
        embedding_service=emb,  # type: ignore[arg-type]
        rag_service=rag,
        session_service=sess,
        rl_registry=rl_reg,
    )
    app = create_app(container=container)
    return TestClient(app)


def test_health_frontend_and_reference_endpoints(tmp_path: Path):
    client = _build_test_client(tmp_path)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Personalized Learning System" in r_root.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cog = client.get("/cognitive-types")
    assert r_cog.status_code == 200
    assert len(r_cog.json()["cognitive_types"]) == 48

    r_rag = client.get("/rag/status")
    assert r_rag.status_code == 200
    assert r_rag.json()["content_material_files"] == 1


def test_integrated_chat_evaluate_rl_and_history_flow(tmp_path: Path):
    client = _build_test_client(tmp_path)

    # 1. /retrieve
    r_ret = client.post("/retrieve", json={"query": "Dekomposisi masalah besar", "cognitive": "1PAR", "k": 2})
    assert r_ret.status_code == 200
    assert r_ret.json()["count"] >= 1

    # 2. /chat dengan RL aktif + adaptive strategy
    r_chat = client.post(
        "/chat",
        json={
            "message": "Jelaskan dekomposisi dan Bubble Sort",
            "cognitive": "1PAR",
            "session_id": "mhs-int-01",
            "prompt_strategy": "adaptive",
            "use_rl": True,
        },
    )
    assert r_chat.status_code == 200
    chat_data = r_chat.json()
    assert chat_data["cognitive"] == "1PAR"
    assert chat_data["followup_question"].endswith("?")
    assert chat_data["rl"]["enabled"] is True
    assert chat_data["rl"]["phase"] == "seeding"

    # 3. /chat dengan strategi CoT (PE terintegrasi)
    r_cot = client.post(
        "/chat",
        json={
            "message": "Jelaskan dekomposisi",
            "cognitive": "1PAR",
            "session_id": "mhs-int-01",
            "prompt_strategy": "cot",
        },
    )
    assert r_cot.status_code == 200
    assert "Jawaban akhir CoT" in r_cot.json()["reply"]
    assert r_cot.json()["followup_question"] == ""

    # 4. /evaluate benar -> otomatis update RLAgent & promote mastery level
    r_eval = client.post(
        "/evaluate",
        json={
            "answer": "BENAR_KEY memecah masalah besar",
            "correct_answer": chat_data["reply"],
            "active_question": chat_data["followup_question"],
            "wrong_count": 0,
            "cognitive": "1PAR",
            "session_id": "mhs-int-01",
            "use_rl": True,
            "t_answer_seconds": 40.0,
        },
    )
    assert r_eval.status_code == 200
    eval_data = r_eval.json()
    assert eval_data["is_correct"] is True
    assert eval_data["rl"]["mastery_event"] == "PROMOTE"
    assert eval_data["rl"]["mastery_level"] == 2

    # 5. /history & /download-history
    r_hist = client.get("/history?format=json")
    assert r_hist.status_code == 200
    assert len(r_hist.json()["history"]) == 2
    assert client.get("/download-history?format=csv").status_code == 200


def test_pe_and_rl_dedicated_endpoints(tmp_path: Path):
    client = _build_test_client(tmp_path)

    # PE endpoints
    assert client.get("/pe/strategies").status_code == 200
    r_pe = client.post(
        "/pe/generate",
        json={"question": "Apa itu dekomposisi?", "strategy": "few-shot", "use_rag": True},
    )
    assert r_pe.status_code == 200
    assert "Few-Shot" in r_pe.json()["answer"]

    # RL endpoints
    assert client.get("/rl/profiles").status_code == 200
    r_sess = client.post("/rl/session", json={"session_id": "rl-01", "seeding_lt": "TGI"})
    assert r_sess.status_code == 200
    r_sel = client.post("/rl/select", json={"session_id": "rl-01"})
    assert r_sel.status_code == 200
    assert r_sel.json()["learning_type"] == "TGI"

    r_rec = client.post(
        "/rl/record",
        json={
            "session_id": "rl-01",
            "learning_type": "TGI",
            "is_correct": True,
            "n_attempt": 1,
            "t_answer_seconds": 35.0,
        },
    )
    assert r_rec.status_code == 200
    assert r_rec.json()["mastery_level"] == 2

    r_sim = client.post("/rl/simulate", json={"profile": "pattern_lean", "n_questions": 20, "seed": 42})
    assert r_sim.status_code == 200
    assert r_sim.json()["evaluation"]["n_steps"] == 20
