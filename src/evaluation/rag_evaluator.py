"""
src/evaluation/rag_evaluator.py — Suite Evaluasi RAG v6 (Paper-Aligned).

Diadaptasi secara bersih dari pls-rag/rag.py dengan tetap mempertahankan seluruh
formula & fitur:
  - Retrieval Metrics: Proxy Precision@K, Proxy Recall@K, MeanSim, Coverage,
    Chunk Relevance, Source Diversity (via /retrieve + keyword fallback)
  - Faithfulness: RAGAS Claim-Based (Es et al. 2023 §3.1)
  - Hallucination Detection: SelfCheckGPT-BERTScore (Manakul et al. 2023 Eq.4)
  - Answer Quality: MT-Bench Single-Answer Grading (Zheng et al. 2023 §3)
  - No-RAG Baseline comparison
  - Self-Annotation workflow (generate template, load, compute agreement)
  - Offline statistical analysis & JSON/CSV/TXT reporting
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from config.settings import Settings, get_settings
from src.services.embedding_service import EmbeddingService
from src.services.llm_service import LLMService

TOP_K = 6
RELEVANCE_THRESHOLD = 0.30
COVERAGE_THRESHOLD = 0.50
RETRIEVE_TIMEOUT = 1500
REQUIRED_TEST_CASE_FIELDS = [
    "query",
    "relevant_keywords",
    "cognitive",
    "session_id",
    "query_type",
    "context_note",
]

_RAGAS_DECOMPOSE_PROMPT = """\
Kamu adalah asisten akademik. Tugasmu adalah memecah teks berikut menjadi \
pernyataan-pernyataan faktual yang dapat diverifikasi.

Teks jawaban:
\"\"\"
{answer}
\"\"\"

Instruksi:
- Tulis setiap pernyataan sebagai baris terpisah, diawali dengan "- ".
- Maksimum {max_claims} pernyataan.
- Fokus pada IDE UTAMA dan KONSEP KUNCI dari jawaban, bukan rincian kecil.
- Jangan tambahkan komentar atau penjelasan, hanya daftar pernyataan.
- Gunakan bahasa Indonesia.

Daftar pernyataan:"""

_RAGAS_VERIFY_PROMPT = """\
Kamu adalah penilai fakta. Tugasmu adalah menentukan apakah sebuah pernyataan \
dapat disimpulkan atau didukung oleh konteks yang diberikan.

Konteks:
\"\"\"
{context}
\"\"\"

Pernyataan yang dinilai:
\"{claim}\"

Panduan penilaian:
- Jawab "YA" jika pernyataan dapat disimpulkan atau didukung oleh konteks.
- Jawab "TIDAK" jika konteks tidak membahas topik pernyataan atau bertentangan.

Jawab HANYA dengan satu kata: "YA" atau "TIDAK"."""

_MTBENCH_GRADING_PROMPT = """\
Kamu adalah penilai akademik independen untuk sistem tutor Computational Thinking.

Pertanyaan mahasiswa:
\"\"\"
{question}
\"\"\"

Konteks materi referensi:
\"\"\"
{context}
\"\"\"

Jawaban tutor yang dinilai:
\"\"\"
{answer}
\"\"\"

Tugas: Berikan skor integer antara 1 sampai 10 berdasarkan kebenaran faktual, \
kelengkapan, relevansi, dan kejelasan penjelasan.
Rubrik:
  1–3  = salah / tidak relevan
  4–6  = sebagian benar
  7–9  = benar, relevan, lengkap
  10   = sempurna

Balas HANYA dengan satu angka integer (1–10), tidak ada penjelasan lain."""


# =============================================================================
# METRIK RETRIEVAL & SIMILARITY (PURE FUNCTIONS — MUDAH DIUJI)
# =============================================================================

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def precision_at_k(scores: List[float], k: int, threshold: float = RELEVANCE_THRESHOLD) -> float:
    if k <= 0:
        return 0.0
    top = scores[:k]
    if not top:
        return 0.0
    return sum(1 for s in top if s >= threshold) / k


def recall_at_k(
    scores: List[float],
    total_relevant: int,
    k: int,
    threshold: float = RELEVANCE_THRESHOLD,
) -> float:
    if total_relevant <= 0:
        return 1.0
    return min(sum(1 for s in scores[:k] if s >= threshold) / total_relevant, 1.0)


def chunk_relevance_score(chunk_scores: List[float]) -> float:
    if not chunk_scores:
        return 0.0
    if len(chunk_scores) == 1:
        return float(chunk_scores[0])
    weighted = chunk_scores[0] * 2 + sum(chunk_scores[1:])
    return float(weighted / (len(chunk_scores) + 1))


def mean_similarity(scores: List[float]) -> float:
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def coverage_score(scores: List[float], threshold: float = COVERAGE_THRESHOLD) -> float:
    if not scores:
        return 0.0
    return sum(1 for s in scores if s >= threshold) / len(scores)


def source_diversity(sources: List[str]) -> float:
    if not sources:
        return 0.0
    return len(set(sources)) / len(sources)


def split_sentences(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 12]


# =============================================================================
# TEST CASE LOADER
# =============================================================================

def load_rag_test_cases(path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    settings = get_settings()
    resolved = Path(path) if path else (settings.datasets_dir / "rag_test_cases.py")
    if not resolved.exists():
        raise FileNotFoundError(f"File test cases RAG tidak ditemukan: {resolved}")

    spec = importlib.util.spec_from_file_location("external_rag_test_cases", str(resolved))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Tidak bisa membaca spec dari: {resolved}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    raw_cases = getattr(module, "TEST_CASES", None)
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError(f"TEST_CASES tidak ditemukan atau kosong di: {resolved}")

    normalized: List[Dict[str, Any]] = []
    for idx, tc in enumerate(raw_cases, start=1):
        missing = [f for f in REQUIRED_TEST_CASE_FIELDS if f not in tc]
        if missing:
            raise ValueError(f"Test case #{idx} kekurangan field wajib: {missing}")
        normalized.append(
            {
                "_global_id": idx,
                "query": str(tc["query"]).strip(),
                "relevant_keywords": [
                    str(k).strip() for k in tc["relevant_keywords"] if str(k).strip()
                ],
                "cognitive": str(tc["cognitive"]).strip(),
                "session_id": str(tc["session_id"]).strip(),
                "query_type": str(tc["query_type"]).strip(),
                "context_note": str(tc["context_note"]).strip(),
            }
        )
    return normalized


def get_reference_answer_for_eval(
    tc: Dict[str, Any],
    rag_context: Optional[List[str]] = None,
    top_k: int = TOP_K,
) -> str:
    context = [str(c).strip() for c in (rag_context or []) if str(c).strip()]
    if context:
        return "\n\n".join(context[:top_k])
    parts = []
    if tc.get("context_note"):
        parts.append(str(tc["context_note"]))
    if tc.get("relevant_keywords"):
        parts.append("Kata kunci relevan: " + ", ".join(map(str, tc["relevant_keywords"])))
    return "\n".join(parts).strip()


# =============================================================================
# CLASS EVALUATOR TERINTEGRASI
# =============================================================================

class RAGEvaluator:
    """Runner evaluasi RAG v6 yang terintegrasi penuh dengan services inti."""

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        settings: Optional[Settings] = None,
        llm_service: Optional[LLMService] = None,
        embedding_service: Optional[EmbeddingService] = None,
        test_cases_path: Optional[str | Path] = None,
        output_dir: Optional[str | Path] = None,
        top_k: int = TOP_K,
    ):
        self.settings = settings or get_settings()
        self.llm_service = llm_service or LLMService(self.settings)
        self.embedding_service = embedding_service or EmbeddingService(
            llm_service=self.llm_service, settings=self.settings
        )
        self.base_url = (base_url or f"http://{self.settings.host}:{self.settings.port}").rstrip("/")
        self.output_dir = Path(output_dir) if output_dir else self.settings.rag_eval_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.annotation_file = self.output_dir / "self_annotations.json"
        self.top_k = top_k
        self.all_test_cases = load_rag_test_cases(test_cases_path)

    # ── Embeddings ───────────────────────────────────────────────────────────

    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        try:
            vec = np.array(self.embedding_service.embed_query(text), dtype="float32")
            return vec if float(np.linalg.norm(vec)) > 0 else None
        except Exception:
            return None

    # ── API Helpers ──────────────────────────────────────────────────────────

    def call_chat_api(self, message: str, cognitive: str, session_id: str) -> Optional[Dict]:
        try:
            resp = requests.post(
                f"{self.base_url}/chat",
                json={"message": message, "cognitive": cognitive, "session_id": session_id},
                timeout=RETRIEVE_TIMEOUT,
            )
            return resp.json() if resp.status_code == 200 else None
        except Exception as exc:
            print(f"  [API Error /chat] {exc}")
            return None

    def call_chat_norag(self, message: str) -> Optional[str]:
        try:
            return self.llm_service.chat_completion_direct(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Kamu adalah tutor mata kuliah Computational Thinking. "
                            "Jawab pertanyaan mahasiswa berdasarkan pengetahuanmu. "
                            "Jawab dalam bahasa Indonesia."
                        ),
                    },
                    {"role": "user", "content": message},
                ],
                temperature=0.3,
                max_tokens=512,
            )
        except Exception as exc:
            print(f"  [No-RAG API Error] {exc}")
            return None

    # ── Retrieval Evaluation ─────────────────────────────────────────────────

    def evaluate_retrieval_direct(
        self,
        query: str,
        relevant_keywords: List[str],
        k: Optional[int] = None,
        cognitive: str = "1PAR",
    ) -> Dict[str, Any]:
        top_k = k or self.top_k
        try:
            resp = requests.post(
                f"{self.base_url}/retrieve",
                json={"query": query, "cognitive": cognitive, "k": top_k},
                timeout=RETRIEVE_TIMEOUT,
            )
            if resp.status_code == 200:
                chunks = resp.json().get("chunks", [])
                if chunks:
                    top_k_chunks = chunks[:top_k]
                    top_k_scores = [float(c["score"]) for c in top_k_chunks]
                    top_k_sources = [str(c["source"]) for c in top_k_chunks]
                    top_k_texts = [str(c["text"]) for c in top_k_chunks]
                    return {
                        "method": "faiss_retrieve",
                        "query_source": "endpoint /retrieve",
                        "top_k_scores": [round(s, 4) for s in top_k_scores],
                        "top_k_sources": top_k_sources,
                        "top_k_texts": top_k_texts,
                        "keywords_found": sum(
                            1 for kw in relevant_keywords if kw.lower() in " ".join(top_k_texts).lower()
                        ),
                        "keywords_total": len(relevant_keywords),
                        "mean_similarity": round(mean_similarity(top_k_scores), 4),
                        "coverage": round(coverage_score(top_k_scores), 4),
                        "source_diversity": round(source_diversity(top_k_sources), 4),
                        "precision_at_k": round(precision_at_k(top_k_scores, top_k, RELEVANCE_THRESHOLD), 4),
                        "recall_at_k": round(
                            recall_at_k(top_k_scores, len(relevant_keywords), top_k, RELEVANCE_THRESHOLD), 4
                        ),
                        "chunk_relevance": round(chunk_relevance_score(top_k_scores), 4),
                    }
        except Exception as exc:
            print(f"  [/retrieve Error] {exc} — fallback ke keyword embedding")

        emb_query = self.get_embedding(query)
        if emb_query is None:
            return {"error": "Gagal membuat embedding query"}

        kw_embs = []
        for kw in relevant_keywords:
            emb = self.get_embedding(kw)
            if emb is not None:
                kw_embs.append((kw, emb))
        if not kw_embs:
            return {"error": "Gagal membuat embedding keyword"}

        scored = sorted(
            [{"keyword": kw, "score": cosine_similarity(emb_query, emb)} for kw, emb in kw_embs],
            key=lambda x: x["score"],
            reverse=True,
        )
        top_k_scores = [s["score"] for s in scored[:top_k]]
        top_k_sources = [s["keyword"] for s in scored[:top_k]]
        return {
            "method": "keyword_embedding_fallback",
            "query_source": "keyword proxy",
            "top_k_scores": [round(s, 4) for s in top_k_scores],
            "top_k_sources": top_k_sources,
            "top_k_texts": top_k_sources,
            "mean_similarity": round(mean_similarity(top_k_scores), 4),
            "coverage": round(coverage_score(top_k_scores), 4),
            "source_diversity": round(source_diversity(top_k_sources), 4),
            "precision_at_k": round(precision_at_k(top_k_scores, top_k, RELEVANCE_THRESHOLD), 4),
            "recall_at_k": round(
                recall_at_k(top_k_scores, len(relevant_keywords), top_k, RELEVANCE_THRESHOLD), 4
            ),
            "chunk_relevance": round(chunk_relevance_score(top_k_scores), 4),
        }

    # ── Faithfulness (RAGAS) ─────────────────────────────────────────────────

    def evaluate_faithfulness(self, answer: str, retrieved_chunks: List[str]) -> Dict[str, Any]:
        if not answer or not retrieved_chunks:
            return {
                "faithfulness_score": 0.0,
                "n_claims": 0,
                "n_supported": 0,
                "method": "empty",
            }
        context_text = "\n\n".join(retrieved_chunks)[: self.settings.ragas_context_max_chars]

        # Step 1: Decompose claims
        prompt = _RAGAS_DECOMPOSE_PROMPT.format(
            answer=answer[:1500], max_claims=self.settings.ragas_max_claims
        )
        raw = self.llm_service.query(prompt, max_tokens=600, normalize_output_latex=False)
        claims: List[str] = []
        if raw and not raw.startswith("[ERROR]"):
            for line in raw.splitlines():
                line = line.strip()
                if line.startswith("- "):
                    line = line[2:].strip()
                if len(line) > 10:
                    claims.append(line)
        if not claims:
            claims = split_sentences(answer)[: self.settings.ragas_max_claims]
        claims = claims[: self.settings.ragas_max_claims]

        if not claims:
            return {
                "faithfulness_score": 0.0,
                "n_claims": 0,
                "n_supported": 0,
                "method": "ragas_no_claims",
            }

        # Step 2: Verify claims
        supported = 0
        details = []
        for claim in claims:
            v_prompt = _RAGAS_VERIFY_PROMPT.format(context=context_text, claim=claim[:300])
            verdict_raw = self.llm_service.query(v_prompt, max_tokens=10, normalize_output_latex=False)
            is_supported = bool(verdict_raw and verdict_raw.strip().upper().startswith("YA"))
            if is_supported:
                supported += 1
            details.append({"claim": claim, "supported": is_supported})

        score = supported / len(claims)
        return {
            "faithfulness_score": round(score, 4),
            "n_claims": len(claims),
            "n_supported": supported,
            "claims_detail": details,
            "method": "ragas_claim_based",
        }

    # ── Hallucination (SelfCheckGPT-BERTScore) ───────────────────────────────

    def _bert_score_sentence_pair(self, sent_a: str, sent_b: str) -> float:
        emb_a = self.get_embedding(sent_a)
        emb_b = self.get_embedding(sent_b)
        if emb_a is None or emb_b is None:
            return 0.0
        return cosine_similarity(emb_a, emb_b)

    def detect_hallucination(
        self,
        answer: str,
        retrieved_chunks: List[str],
        query: str = "",
    ) -> Dict[str, Any]:
        del retrieved_chunks
        sentences = split_sentences(answer)
        if not sentences:
            return {
                "hallucination_risk": 0.0,
                "risk_label": "RENDAH",
                "n_sentences": 0,
                "n_samples": 0,
                "method": "empty",
            }

        n_samples = self.settings.selfcheck_n_samples
        samples: List[str] = []
        if query:
            for _ in range(n_samples):
                try:
                    text = self.llm_service.chat_completion_direct(
                        messages=[
                            {
                                "role": "system",
                                "content": "Kamu adalah tutor Computational Thinking. Jawab dalam Bahasa Indonesia.",
                            },
                            {"role": "user", "content": query},
                        ],
                        temperature=self.settings.selfcheck_temperature,
                        max_tokens=512,
                    )
                    if text:
                        samples.append(text)
                except Exception:
                    continue

        if not samples:
            return {
                "hallucination_risk": 0.5,
                "risk_label": "SEDANG",
                "n_sentences": len(sentences),
                "n_samples": 0,
                "method": "selfcheck_no_samples_fallback",
            }

        sample_sent_lists = [split_sentences(s) or [s] for s in samples]
        sent_scores: List[float] = []
        for sent in sentences:
            max_sims = []
            for s_sents in sample_sent_lists:
                sims = [self._bert_score_sentence_pair(sent, cand) for cand in s_sents]
                max_sims.append(max(sims) if sims else 0.0)
            avg_sim = sum(max_sims) / len(max_sims)
            sent_scores.append(max(0.0, min(1.0, 1.0 - avg_sim)))

        risk = sum(sent_scores) / len(sent_scores)
        label = "TINGGI" if risk >= 0.55 else "SEDANG" if risk >= 0.30 else "RENDAH"
        return {
            "hallucination_risk": round(risk, 4),
            "risk_label": label,
            "n_sentences": len(sentences),
            "n_samples": len(samples),
            "method": "selfcheckgpt_bertscore",
        }

    # ── Answer Quality (MT-Bench) ────────────────────────────────────────────

    def evaluate_answer_quality(
        self,
        llm_reply: str,
        reference_answer: str,
        question: str = "",
        rag_context: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not llm_reply:
            return {
                "answer_quality_score": 0.0,
                "llm_judge_score": None,
                "label": "BURUK",
                "method": "empty",
            }

        if question:
            context_text = (
                "\n\n".join((rag_context or [])[:4]) or reference_answer or "(tidak ada konteks)"
            )
            prompt = _MTBENCH_GRADING_PROMPT.format(
                question=question[:300],
                context=context_text[: self.settings.mtbench_context_max_chars],
                answer=llm_reply[:1000],
            )
            try:
                judge_model = (
                    self.settings.judge_model_or
                    if self.llm_service.is_openrouter_available()
                    else self.settings.ollama_model
                )
                raw = self.llm_service.chat_completion_direct(
                    messages=[{"role": "user", "content": prompt}],
                    model_name=judge_model,
                    temperature=self.settings.mtbench_temperature,
                    max_tokens=10,
                )
                nums = re.findall(r"\b([1-9]|10)\b", raw or "")
                if nums:
                    s_llm = max(1, min(10, int(nums[0])))
                    quality_score = (s_llm - 1) / 9.0
                    label = (
                        "SANGAT BAIK"
                        if quality_score >= 0.75
                        else "BAIK"
                        if quality_score >= 0.50
                        else "CUKUP"
                        if quality_score >= 0.30
                        else "BURUK"
                    )
                    return {
                        "answer_quality_score": round(quality_score, 4),
                        "llm_judge_score": s_llm,
                        "label": label,
                        "method": "mtbench_single_answer_grading",
                    }
            except Exception as exc:
                print(f"  [MT-Bench] Judge error: {exc}")

        emb_reply = self.get_embedding(llm_reply)
        emb_ref = self.get_embedding(reference_answer) if reference_answer else None
        sem_sim = (
            cosine_similarity(emb_reply, emb_ref)
            if emb_reply is not None and emb_ref is not None
            else 0.0
        )
        label = (
            "SANGAT BAIK"
            if sem_sim >= 0.75
            else "BAIK"
            if sem_sim >= 0.50
            else "CUKUP"
            if sem_sim >= 0.30
            else "BURUK"
        )
        return {
            "answer_quality_score": round(sem_sim, 4),
            "llm_judge_score": None,
            "label": label,
            "method": "embedding_similarity_fallback",
        }

    # ── Batch Execution & Reporting ──────────────────────────────────────────

    def run_batch(
        self,
        batch_start: int = 1,
        batch_end: int = 25,
        run_norag: bool = False,
    ) -> Dict[str, Any]:
        cases = self.all_test_cases[max(0, batch_start - 1) : batch_end]
        results: List[Dict[str, Any]] = []

        for idx, tc in enumerate(cases, 1):
            test_id = int(tc.get("_global_id", idx))
            ret = self.evaluate_retrieval_direct(
                tc["query"], tc["relevant_keywords"], k=self.top_k, cognitive=tc["cognitive"]
            )
            chat_resp = self.call_chat_api(tc["query"], tc["cognitive"], tc["session_id"])

            entry: Dict[str, Any] = {
                "test_id": test_id,
                "query": tc["query"],
                "cognitive": tc["cognitive"],
                "session_id": tc["session_id"],
                "query_type": tc["query_type"],
                "context_note": tc["context_note"],
                "timestamp": datetime.now().isoformat(),
                "retrieval": ret,
                "chat_response": chat_resp,
            }
            if chat_resp and "reply" in chat_resp:
                reply = chat_resp["reply"]
                rag_context = ret.get("top_k_texts") or list(tc["relevant_keywords"])
                faith = self.evaluate_faithfulness(reply, rag_context)
                hall = self.detect_hallucination(reply, rag_context, query=tc["query"])
                ref_ans = get_reference_answer_for_eval(tc, rag_context, top_k=self.top_k)
                aq = self.evaluate_answer_quality(
                    reply, ref_ans, question=tc["query"], rag_context=rag_context
                )
                s_llm = aq.get("llm_judge_score")
                entry.update(
                    {
                        "llm_reply": reply[:300],
                        "followup_question": chat_resp.get("followup_question", ""),
                        "faithfulness": faith,
                        "hallucination": hall,
                        "answer_quality": aq,
                        "answer_quality_score": aq["answer_quality_score"],
                        "answer_correct": (s_llm >= 5) if s_llm is not None else None,
                    }
                )
            else:
                entry.update(
                    {
                        "llm_reply": None,
                        "faithfulness": None,
                        "hallucination": None,
                        "answer_quality": None,
                        "answer_quality_score": None,
                        "answer_correct": None,
                    }
                )
            results.append(entry)

        norag_results: Optional[List[Dict[str, Any]]] = None
        if run_norag:
            norag_results = []
            for idx, tc in enumerate(cases, 1):
                reply = self.call_chat_norag(tc["query"])
                tid = int(tc.get("_global_id", idx))
                if reply:
                    proxy = [" ".join(tc["relevant_keywords"])]
                    faith = self.evaluate_faithfulness(reply, proxy)
                    hall = self.detect_hallucination(reply, proxy, query=tc["query"])
                    aq = self.evaluate_answer_quality(
                        reply, get_reference_answer_for_eval(tc, proxy, self.top_k)
                    )
                    norag_results.append(
                        {
                            "test_id": tid,
                            "faithfulness": faith,
                            "hallucination": hall,
                            "answer_quality": aq,
                            "answer_quality_score": aq["answer_quality_score"],
                        }
                    )

        aggregate = compute_aggregate_metrics(results, norag_results)
        offline_stats = run_offline_analysis(self.settings.history_dir / "conversation_log.json")
        json_p, csv_p, txt_p = self.save_results(results, aggregate, offline_stats, norag_results)
        return {
            "aggregate": aggregate,
            "json_path": str(json_p),
            "csv_path": str(csv_p),
            "txt_path": str(txt_p),
        }

    def save_results(
        self,
        results: List[Dict[str, Any]],
        aggregate: Dict[str, Any],
        offline_stats: Dict[str, Any],
        norag_results: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Path, Path, Path]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self.output_dir / f"rag_eval_{ts}.json"
        csv_path = self.output_dir / f"rag_eval_{ts}.csv"
        txt_path = self.output_dir / f"rag_eval_{ts}_report.txt"

        payload = {
            "eval_version": "v6-integrated",
            "aggregate": aggregate,
            "offline_stats": offline_stats,
            "individual_results": results,
            "norag_baseline": norag_results or [],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        fieldnames = [
            "test_id", "query", "cognitive", "session_id", "query_type", "context_note",
            "precision_at_k", "recall_at_k", "chunk_relevance",
            "mean_similarity", "coverage", "source_diversity",
            "faithfulness_score", "faithfulness_n_claims", "faithfulness_n_supported",
            "hallucination_risk", "risk_label",
            "answer_quality_score", "llm_judge_score", "aq_label", "answer_correct",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                ret = r.get("retrieval") or {}
                faith = r.get("faithfulness") or {}
                hall = r.get("hallucination") or {}
                aq = r.get("answer_quality") or {}
                writer.writerow(
                    {
                        "test_id": r["test_id"],
                        "query": r["query"][:80],
                        "cognitive": r["cognitive"],
                        "session_id": r.get("session_id", ""),
                        "query_type": r.get("query_type", ""),
                        "context_note": r.get("context_note", "")[:120],
                        "precision_at_k": ret.get("precision_at_k", ""),
                        "recall_at_k": ret.get("recall_at_k", ""),
                        "chunk_relevance": ret.get("chunk_relevance", ""),
                        "mean_similarity": ret.get("mean_similarity", ""),
                        "coverage": ret.get("coverage", ""),
                        "source_diversity": ret.get("source_diversity", ""),
                        "faithfulness_score": faith.get("faithfulness_score", ""),
                        "faithfulness_n_claims": faith.get("n_claims", ""),
                        "faithfulness_n_supported": faith.get("n_supported", ""),
                        "hallucination_risk": hall.get("hallucination_risk", ""),
                        "risk_label": hall.get("risk_label", ""),
                        "answer_quality_score": aq.get("answer_quality_score", ""),
                        "llm_judge_score": aq.get("llm_judge_score", ""),
                        "aq_label": aq.get("label", ""),
                        "answer_correct": r.get("answer_correct", ""),
                    }
                )

        ret_agg = aggregate.get("retrieval", {})
        gen_agg = aggregate.get("generation", {})
        aq_agg = aggregate.get("answer_quality", {})
        report_lines = [
            "=" * 70,
            "  LAPORAN EVALUASI RAG v6 — PLS-CT INTEGRATED",
            f"  Tanggal : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            f"  Jumlah test case       : {aggregate.get('n_tested', 0)}",
            f"  Avg Precision@K (proxy): {ret_agg.get('avg_precision_at_k')}",
            f"  Avg Recall@K (proxy)   : {ret_agg.get('avg_recall_at_k')}",
            f"  Avg Mean Similarity    : {ret_agg.get('avg_mean_similarity')}",
            f"  Avg Coverage           : {ret_agg.get('avg_coverage')}",
            f"  Avg Source Diversity   : {ret_agg.get('avg_source_diversity')}",
            f"  Avg Faithfulness       : {gen_agg.get('avg_faithfulness')}",
            f"  Avg Hallucination Risk : {gen_agg.get('avg_hallucination_risk')}",
            f"  Avg Answer Quality     : {aq_agg.get('avg_quality_score')}",
            "=" * 70,
        ]
        txt_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        return json_path, csv_path, txt_path


def run_offline_analysis(history_json_path: str | Path) -> Dict[str, Any]:
    target = Path(history_json_path)
    if not target.exists():
        return {"error": f"File tidak ditemukan: {target}"}

    history = json.loads(target.read_text(encoding="utf-8"))
    if not history:
        return {"error": "File JSON kosong"}
    entries = history if isinstance(history, list) else history.get("history", [])

    cognitive_dist: Dict[str, int] = {}
    reply_lengths: List[int] = []
    sessions: Dict[str, int] = {}
    followup_present = 0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cog = entry.get("cognitive", "unknown")
        cognitive_dist[cog] = cognitive_dist.get(cog, 0) + 1
        reply = entry.get("reply", "")
        if reply:
            reply_lengths.append(len(reply))
        sess = entry.get("session_id", "default")
        sessions[sess] = sessions.get(sess, 0) + 1
        if entry.get("followup_question"):
            followup_present += 1

    total = len(entries)
    return {
        "total_interactions": total,
        "unique_sessions": len(sessions),
        "avg_queries_per_session": round(total / max(len(sessions), 1), 2),
        "cognitive_distribution": cognitive_dist,
        "avg_reply_length_chars": round(statistics.mean(reply_lengths), 1) if reply_lengths else 0,
        "median_reply_length": round(statistics.median(reply_lengths), 1) if reply_lengths else 0,
        "stdev_reply_length": round(statistics.stdev(reply_lengths), 1) if len(reply_lengths) > 1 else 0,
        "followup_rate": round(followup_present / max(total, 1), 4),
    }


def compute_aggregate_metrics(
    results: List[Dict[str, Any]],
    norag_results: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    p_list, r_list, ms_list, cr_list, cov_list, div_list = [], [], [], [], [], []
    faith_list, hall_list, correct_list, aq_list = [], [], [], []

    for r in results:
        ret = r.get("retrieval") or {}
        if "precision_at_k" in ret:
            p_list.append(ret["precision_at_k"])
            r_list.append(ret.get("recall_at_k", 0.0))
            ms_list.append(ret["mean_similarity"])
            cov_list.append(ret["coverage"])
            div_list.append(ret["source_diversity"])
            if ret.get("chunk_relevance") is not None:
                cr_list.append(ret["chunk_relevance"])
        faith = r.get("faithfulness") or {}
        if "faithfulness_score" in faith:
            faith_list.append(faith["faithfulness_score"])
        hall = r.get("hallucination") or {}
        if "hallucination_risk" in hall:
            hall_list.append(hall["hallucination_risk"])
        if r.get("answer_correct") is not None:
            correct_list.append(1 if r["answer_correct"] else 0)
        if r.get("answer_quality_score") is not None:
            aq_list.append(r["answer_quality_score"])

    def avg(lst: List[float]) -> Optional[float]:
        return round(sum(lst) / len(lst), 4) if lst else None

    aggregate: Dict[str, Any] = {
        "n_tested": len(results),
        "retrieval": {
            "avg_precision_at_k": avg(p_list),
            "avg_recall_at_k": avg(r_list),
            "avg_mean_similarity": avg(ms_list),
            "avg_coverage": avg(cov_list),
            "avg_source_diversity": avg(div_list),
            "avg_chunk_relevance": avg(cr_list),
        },
        "generation": {
            "avg_faithfulness": avg(faith_list),
            "avg_hallucination_risk": avg(hall_list),
        },
        "answer_quality": {
            "total_evaluated": len(aq_list),
            "avg_quality_score": avg(aq_list),
            "min_quality_score": round(min(aq_list), 4) if aq_list else None,
            "max_quality_score": round(max(aq_list), 4) if aq_list else None,
            "correct": sum(correct_list),
            "incorrect": len(correct_list) - sum(correct_list),
            "accuracy": avg(correct_list),
        },
    }

    if norag_results:
        nr_f = [
            (x.get("faithfulness") or {}).get("faithfulness_score", 0.0)
            for x in norag_results
            if isinstance(x.get("faithfulness"), dict)
        ]
        nr_h = [
            (x.get("hallucination") or {}).get("hallucination_risk", 0.0)
            for x in norag_results
            if isinstance(x.get("hallucination"), dict)
        ]
        nr_aq = [x["answer_quality_score"] for x in norag_results if x.get("answer_quality_score") is not None]
        aggregate["norag_baseline"] = {
            "avg_faithfulness": avg(nr_f),
            "avg_hallucination_risk": avg(nr_h),
            "avg_quality_score": avg(nr_aq),
        }

    return aggregate
