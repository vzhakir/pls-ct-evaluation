"""
src/api/routes/tutor.py — Endpoint Tutor Terpadu (RAG + Prompt Engineering + RL).

Mempertahankan seluruh endpoint dan kontrak respons dari pls-rag/api.py
(`/`, `/cognitive-types`, `/chat`, `/evaluate`, `/history`, `/download-history`),
serta mengintegrasikan:
  1. Pilihan strategi prompt (adaptive | zero-shot | few-shot | cot) dari pls-pe.
  2. Adaptasi tipe kognitif & level mastery otomatis lewat RLAgent dari pls-rl.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from src.api.container import AppContainer
from src.api.schemas import ChatRequest, EvalRequest
from src.core.cognitive import (
    DEFAULT_COGNITIVE_TYPE,
    VALID_COGNITIVE_TYPES,
    cognitive_label,
    extract_learning_type,
    is_valid_cognitive_type,
)
from src.services.llm_service import DEFAULT_PE_SYSTEM_PROMPT, DEFAULT_TUTOR_SYSTEM_PROMPT
from src.services.prompt_service import (
    build_adaptive_tutor_prompt,
    build_followup_prompt,
    build_pe_prompt,
    build_scaffolding_feedback_prompt,
    build_strict_eval_prompt,
    get_scaffold_level,
    parse_strict_eval_response,
)

router = APIRouter()


def _container(request: Request) -> AppContainer:
    return request.app.state.container


@router.get("/", include_in_schema=False)
def serve_index(request: Request):
    index_path = _container(request).settings.frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"error": "index.html tidak ditemukan"}, status_code=404)


@router.get("/cognitive-types", summary="Daftar semua 48 kode tipe kognitif", tags=["Referensi"])
def list_cognitive_types():
    return {
        "cognitive_types": [
            {"code": ct, "label": cognitive_label(ct)} for ct in VALID_COGNITIVE_TYPES
        ]
    }


@router.post("/chat", summary="Kirim pertanyaan dan terima respons tutor terpadu", tags=["Tutor"])
def chat_endpoint(req: ChatRequest, request: Request):
    c = _container(request)
    session_id = req.session_id
    history = c.session_service.get_session_history(session_id)
    requested_cognitive = req.cognitive.strip().upper()

    if not is_valid_cognitive_type(requested_cognitive):
        return JSONResponse(
            {
                "error": (
                    f"Tipe kognitif '{requested_cognitive}' tidak valid. "
                    "Lihat GET /cognitive-types."
                )
            },
            status_code=422,
        )

    # ── Integrasi RL: pilih kode kognitif adaptif jika use_rl=True ─────────
    rl_info: Optional[Dict[str, Any]] = None
    cognitive_code = requested_cognitive
    if req.use_rl:
        seeding_lt = extract_learning_type(requested_cognitive)
        agent = c.rl_registry.get_agent(
            session_id=session_id,
            category=req.category,
            seeding_lt=seeding_lt,
        )
        cognitive_code, selected_lt, _ = agent.select_cognitive_code()
        rl_info = {
            "enabled": True,
            "selected_lt": selected_lt,
            "selected_cognitive": cognitive_code,
            "phase": agent.phase,
            "seeding_remaining": agent.seeding_remaining,
            "epsilon": round(agent.epsilon, 4),
            "mastery_level": agent.mastery_levels[selected_lt],
            "current_recommendation": agent._current_best_lt(),
        }

    # ── Integrasi RAG: retrieval konten + profil pedagogi terpisah ─────────
    label = cognitive_label(cognitive_code)
    rag_chunks = c.rag_service.retrieve_relevant_chunks(req.message, cognitive_code, k=req.top_k)
    context = c.rag_service.format_context(rag_chunks, include_score=(req.prompt_strategy != "adaptive"))
    cognitive_profile = c.rag_service.load_cognitive_profile(cognitive_code)
    history_txt = c.session_service.format_history_as_text(history)

    # ── Integrasi Prompt Engineering: pilih builder sesuai prompt_strategy ─
    if req.prompt_strategy == "adaptive":
        prompt = build_adaptive_tutor_prompt(
            message=req.message,
            context=context,
            history_txt=history_txt,
            label=label,
            cognitive_code=cognitive_code,
            cognitive_profile=cognitive_profile,
        )
        reply, model_used = c.llm_service.query_with_meta(
            prompt, system_prompt=DEFAULT_TUTOR_SYSTEM_PROMPT
        )
        followup_raw = c.llm_service.query(
            build_followup_prompt(reply, context, label),
            system_prompt=DEFAULT_TUTOR_SYSTEM_PROMPT,
        ).strip()
        followup_lines = [ln.strip() for ln in followup_raw.splitlines() if ln.strip()]
        followup = followup_lines[-1] if followup_lines else followup_raw
    else:
        prompt = build_pe_prompt(
            strategy=req.prompt_strategy,
            question=req.message,
            context=context,
        )
        reply, model_used = c.llm_service.query_with_meta(
            prompt, system_prompt=DEFAULT_PE_SYSTEM_PROMPT
        )
        followup = ""

    history.add_user_message(req.message)
    history.add_ai_message(reply)

    c.session_service.append_record(
        {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
            "cognitive": cognitive_code,
            "prompt_strategy": req.prompt_strategy,
            "use_rl": req.use_rl,
            "user_message": req.message,
            "reply": reply,
            "followup_question": followup,
            "model_used": model_used,
        }
    )

    response_payload: Dict[str, Any] = {
        "reply": reply,
        "followup_question": followup,
        "cognitive": cognitive_code,
        "prompt_strategy": req.prompt_strategy,
        "session_id": session_id,
        "model_used": model_used,
        "retrieved_sources": [ch["source"] for ch in rag_chunks],
    }
    if rl_info is not None:
        response_payload["rl"] = rl_info
    return response_payload


@router.post("/evaluate", summary="Evaluasi jawaban mahasiswa + scaffolding + update RL", tags=["Tutor"])
def evaluate_answer(req: EvalRequest, request: Request):
    c = _container(request)
    session_id = req.session_id
    history = c.session_service.get_session_history(session_id)

    cognitive_code = req.cognitive.strip().upper()
    if not is_valid_cognitive_type(cognitive_code):
        cognitive_code = DEFAULT_COGNITIVE_TYPE
    label = cognitive_label(cognitive_code)
    answer = req.answer.strip()

    hint_level, feedback_instruction = get_scaffold_level(req.wrong_count)

    rag_chunks = c.rag_service.retrieve_relevant_chunks(
        f"Kunci: {req.correct_answer}. Jawaban mahasiswa: {answer}",
        cognitive_code,
    )
    context = c.rag_service.format_context(rag_chunks)
    history_txt = c.session_service.format_history_as_text(history)
    cognitive_profile = c.rag_service.load_cognitive_profile(cognitive_code)

    # Evaluasi ketat
    eval_prompt = build_strict_eval_prompt(
        answer=answer,
        correct_answer=req.correct_answer,
        active_question=req.active_question,
        context=context,
        history_txt=history_txt,
        label=label,
    )
    raw_eval = c.llm_service.query(eval_prompt, system_prompt=DEFAULT_TUTOR_SYSTEM_PROMPT)
    is_correct, evaluation_reasoning = parse_strict_eval_response(raw_eval)

    # Umpan balik adaptif
    if is_correct:
        feedback_clean = "✅ Jawaban kamu benar."
        followup = ""
        model_used = "none"
    else:
        fb_prompt = build_scaffolding_feedback_prompt(
            answer=answer,
            correct_answer=req.correct_answer,
            evaluation_reasoning=evaluation_reasoning,
            hint_level=hint_level,
            feedback_instruction=feedback_instruction,
            context=context,
            history_txt=history_txt,
            label=label,
            cognitive_code=cognitive_code,
            cognitive_profile=cognitive_profile,
        )
        feedback_clean, model_used = c.llm_service.query_with_meta(
            fb_prompt, system_prompt=DEFAULT_TUTOR_SYSTEM_PROMPT
        )
        followup_raw = c.llm_service.query(
            build_followup_prompt(feedback_clean, context, label),
            system_prompt=DEFAULT_TUTOR_SYSTEM_PROMPT,
        ).strip()
        followup_lines = [ln.strip() for ln in followup_raw.splitlines() if ln.strip()]
        followup = followup_lines[-1] if followup_lines else followup_raw

    history.add_user_message(f"[JAWABAN MAHASISWA] {answer}")
    history.add_ai_message(f"[UMPAN BALIK TUTOR] {feedback_clean}")

    # ── Integrasi RL: perbarui state RLAgent secara otomatis jika use_rl=True
    rl_update: Optional[Dict[str, Any]] = None
    if req.use_rl:
        lt = extract_learning_type(cognitive_code)
        agent = c.rl_registry.get_agent(
            session_id=session_id,
            category=req.category,
            seeding_lt=lt,
        )
        n_attempt = min(5, req.wrong_count + 1)
        step = agent.record_response(
            learning_type=lt,
            is_correct=is_correct,
            n_attempt=n_attempt,
            t_answer_seconds=req.t_answer_seconds,
        )
        rl_update = {
            "step_num": step["step_num"],
            "learning_type": step["learning_type"],
            "mastery_code": step["mastery_code"],
            "mastery_level": step["mastery_level"],
            "mastery_label": step["mastery_label"],
            "mastery_event": step["mastery_event"],
            "reward": round(float(step["reward"]), 4),
            "epsilon": round(float(step["epsilon"]), 4),
            "phase": step["phase"],
            "seeding_remaining": step["seeding_remaining"],
            "current_recommendation": step["current_recommendation"],
            "recommended_cognitive_code": step["recommended_cognitive_code"],
            "lt_changed": step["lt_changed"],
        }

    response_payload: Dict[str, Any] = {
        "is_correct": is_correct,
        "feedback": feedback_clean,
        "hint_level": hint_level,
        "followup_question": followup,
        "cognitive": cognitive_code,
        "session_id": session_id,
        "model_used": model_used,
    }
    if rl_update is not None:
        response_payload["rl"] = rl_update
    return response_payload


@router.get("/history", summary="Ambil riwayat percakapan", tags=["Riwayat"])
def get_history(request: Request, format: str = "json"):
    sess = _container(request).session_service
    if not sess.conversation_history:
        return {"history": []} if format == "json" else {"data": ""}
    if format == "json":
        return {"history": sess.conversation_history}
    return {"data": sess.format_all_as_txt()}


@router.get("/download-history", summary="Unduh riwayat percakapan JSON/CSV", tags=["Riwayat"])
def download_history(request: Request, format: str = "json"):
    sess = _container(request).session_service
    if format.lower() == "csv":
        path, media, fname = sess.csv_path, "text/csv", f"{sess.HISTORY_FILE_BASE}.csv"
    else:
        path, media, fname = sess.json_path, "application/json", f"{sess.HISTORY_FILE_BASE}.json"
    if not path.exists():
        return JSONResponse({"error": "Belum ada riwayat percakapan."}, status_code=404)
    return FileResponse(str(path), media_type=media, filename=fname)
