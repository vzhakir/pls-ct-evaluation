"""src/api/routes/rl.py — Endpoint Reinforcement Learning Pedagogy Selector & Evaluasi RL."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.api.container import AppContainer
from src.api.schemas import (
    RLRecordRequest,
    RLSelectRequest,
    RLSessionCreateRequest,
    RLSimulateRequest,
)
from src.core.cognitive import LEARNING_TYPES
from src.evaluation.rl_evaluator import run_all_evaluations, run_rl_simulation
from src.rl.simulator import PROFILES

router = APIRouter(prefix="/rl", tags=["Reinforcement Learning"])


def _container(request: Request) -> AppContainer:
    return request.app.state.container


@router.get("/profiles", summary="Daftar seluruh profil simulasi mahasiswa")
def list_rl_profiles():
    return {
        "learning_types": LEARNING_TYPES,
        "profiles": {
            name: {"label": cfg["label"], "desc": cfg["desc"]}
            for name, cfg in PROFILES.items()
        },
    }


@router.get("/stats", summary="Statistik global seluruh sesi RL aktif")
def rl_global_stats(request: Request):
    return _container(request).rl_registry.global_stats()


@router.post("/session", summary="Buat atau inisialisasi sesi RLAgent")
def create_or_get_rl_session(req: RLSessionCreateRequest, request: Request):
    reg = _container(request).rl_registry
    if req.seeding_lt and req.seeding_lt.strip().upper() not in LEARNING_TYPES:
        return JSONResponse(
            {"error": f"seeding_lt tidak valid. Gunakan salah satu: {LEARNING_TYPES}"},
            status_code=422,
        )
    agent = reg.get_agent(
        session_id=req.session_id,
        category=req.category,
        seeding_lt=req.seeding_lt,
        seeding_questions=req.seeding_questions,
    )
    return agent.summary()


@router.get("/session/{session_id}", summary="Ambil ringkasan state & rekomendasi RL untuk sesi")
def get_rl_session(session_id: str, request: Request):
    reg = _container(request).rl_registry
    if not reg.has_session(session_id):
        return JSONResponse({"error": f"Sesi RL '{session_id}' tidak ditemukan."}, status_code=404)
    return reg.get_agent(session_id).summary()


@router.delete("/session/{session_id}", summary="Hapus sesi RL dari memori")
def delete_rl_session(session_id: str, request: Request):
    deleted = _container(request).rl_registry.delete_session(session_id)
    if not deleted:
        return JSONResponse({"error": f"Sesi RL '{session_id}' tidak ditemukan."}, status_code=404)
    return {"deleted": True, "session_id": session_id}


@router.post("/select", summary="Pilih Learning Type & kode kognitif adaptif berikutnya")
def rl_select_action(req: RLSelectRequest, request: Request):
    reg = _container(request).rl_registry
    agent = reg.get_agent(
        session_id=req.session_id,
        category=req.category,
        seeding_lt=req.seeding_lt,
    )
    cognitive_code, lt, action_idx = agent.select_cognitive_code()
    return {
        "session_id": req.session_id,
        "learning_type": lt,
        "action_idx": action_idx,
        "cognitive_code": cognitive_code,
        "phase": agent.phase,
        "seeding_remaining": agent.seeding_remaining,
        "epsilon": round(agent.epsilon, 4),
    }


@router.post("/record", summary="Catat hasil jawaban mahasiswa dan perbarui bandit RL")
def rl_record_response(req: RLRecordRequest, request: Request):
    lt = req.learning_type.strip().upper()
    if lt not in LEARNING_TYPES:
        return JSONResponse(
            {"error": f"learning_type '{lt}' tidak valid. Valid: {LEARNING_TYPES}"},
            status_code=422,
        )
    agent = _container(request).rl_registry.get_agent(
        session_id=req.session_id,
        category=req.category,
    )
    step = agent.record_response(
        learning_type=lt,
        is_correct=req.is_correct,
        n_attempt=req.n_attempt,
        t_answer_seconds=req.t_answer_seconds,
        mastery_code=req.mastery_code,
    )
    return step


@router.get("/evaluate/{session_id}", summary="Evaluasi sesi RL (KT-AUC, Reward Decomposition, OPE-DR)")
def rl_evaluate_session(session_id: str, request: Request):
    reg = _container(request).rl_registry
    if not reg.has_session(session_id):
        return JSONResponse({"error": f"Sesi RL '{session_id}' tidak ditemukan."}, status_code=404)
    agent = reg.get_agent(session_id)
    return run_all_evaluations(session_id, agent)


@router.post("/simulate", summary="Jalankan simulasi RL cepat dan kembalikan ringkasan + evaluasi")
def rl_simulate(req: RLSimulateRequest):
    if req.profile not in PROFILES:
        return JSONResponse(
            {"error": f"Profil '{req.profile}' tidak dikenal.", "available": sorted(PROFILES.keys())},
            status_code=422,
        )
    res = run_rl_simulation(
        profile_name=req.profile,
        n_questions=req.n_questions,
        seed=req.seed,
        category=req.category,
        seeding_questions=req.seeding_questions,
        seeding_lt=req.seeding_lt,
    )
    return {
        "session_id": res["session_id"],
        "profile": res["profile"],
        "seed": res["seed"],
        "n_questions": res["n_questions"],
        "summary": res["summary"],
        "evaluation": res["evaluation"],
    }
