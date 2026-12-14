"""
src/services/prompt_service.py — Prompt Builder Terpadu (Adaptive Tutor + Prompt Engineering).

Menggabungkan seluruh template prompt dari:
- pls-rag/api.py : Tutor adaptif (kode & konsep), strict_evaluate,
                   generate_technical_followup, scaffolding feedback.
- pls-pe/test.py : Strategi Prompt Engineering (zero-shot, few-shot, cot),
                   contoh default few-shot, parser strategi, dan loader soal.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core.io_utils import read_json
from src.core.latex import is_code_like

PROMPT_STRATEGIES = ("adaptive", "zero-shot", "few-shot", "cot")
PE_STRATEGIES = ("zero-shot", "few-shot", "cot")

DEFAULT_FEWSHOT_EXAMPLES: List[Dict[str, str]] = [
    {
        "question": "Jelaskan elemen dekomposisi dalam masalah menyusun jadwal belajar mingguan.",
        "answer": (
            "Dekomposisi dilakukan dengan memecah masalah besar menjadi beberapa bagian kecil, "
            "misalnya daftar mata kuliah, tenggat tugas, durasi belajar, tingkat kesulitan, dan waktu kosong. "
            "Setelah itu, setiap bagian diatur menjadi jadwal belajar yang lebih mudah dikelola."
        ),
    },
    {
        "question": "Tuliskan algoritme sederhana untuk menentukan apakah sebuah bilangan genap atau ganjil.",
        "answer": (
            "INPUT: sebuah bilangan n. PROSES: hitung sisa pembagian n dengan 2. "
            "Jika n mod 2 = 0, maka bilangan tersebut genap. Jika tidak, bilangan tersebut ganjil. "
            "OUTPUT: keterangan genap atau ganjil."
        ),
    },
    {
        "question": "Mengapa stack cocok digunakan untuk fitur undo?",
        "answer": (
            "Stack cocok untuk fitur undo karena menggunakan prinsip Last In First Out (LIFO). "
            "Aksi terakhir yang dilakukan pengguna akan menjadi aksi pertama yang dibatalkan, "
            "sehingga urutan pembatalan sesuai dengan urutan penggunaan fitur undo."
        ),
    },
]

SCAFFOLD_LEVELS: Dict[int, Tuple[str, str]] = {
    0: (
        "Evaluasi Awal",
        "Tunjukkan bagian yang kurang tepat secara umum (1-2 kalimat). "
        "Jangan jelaskan terlalu banyak — cukup arahkan.",
    ),
    1: (
        "Petunjuk Terarah",
        "Berikan petunjuk spesifik tentang konsep yang salah (2-3 kalimat). "
        "Sebutkan aspek mana yang perlu diperbaiki tanpa memberi jawaban langsung.",
    ),
    2: (
        "Dukungan Remedial",
        "Uraikan konsep yang salah secara bertahap dalam 3 poin singkat. "
        "Boleh memberi contoh kecil untuk memperjelas.",
    ),
}

DEFAULT_SCAFFOLD: Tuple[str, str] = (
    "Panduan Langkah-demi-Langkah",
    "Jelaskan ulang konsep secara lengkap dengan analogi sederhana, maksimal 3 paragraf. "
    "Pastikan mahasiswa memahami di mana letak kesalahannya.",
)


def parse_strategies(value: str) -> List[str]:
    """Parse string strategi PE ('all' atau 'zero-shot,few-shot,cot')."""
    if value.lower().strip() == "all":
        return list(PE_STRATEGIES)

    alias = {
        "zero": "zero-shot",
        "zeroshot": "zero-shot",
        "zero-shot": "zero-shot",
        "no-shot": "zero-shot",
        "noshot": "zero-shot",
        "few": "few-shot",
        "fewshot": "few-shot",
        "few-shot": "few-shot",
        "cot": "cot",
        "chain-of-thought": "cot",
        "chain_of_thought": "cot",
    }

    out: List[str] = []
    for part in value.split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in alias:
            raise ValueError(
                f"Strategi tidak valid: {part}. Gunakan: all, zero-shot, few-shot, cot"
            )
        norm = alias[key]
        if norm not in out:
            out.append(norm)

    if not out:
        raise ValueError("Tidak ada strategi yang dipilih.")
    return out


def load_fewshot_examples(path: Optional[str | Path] = None) -> List[Dict[str, str]]:
    if not path:
        return list(DEFAULT_FEWSHOT_EXAMPLES)

    raw = read_json(Path(path))
    if isinstance(raw, dict):
        examples = raw.get("examples") or raw.get("data") or raw.get("fewshot_examples")
    else:
        examples = raw

    if not isinstance(examples, list):
        raise ValueError("File few-shot harus berupa list atau dict dengan key 'examples'/'data'.")

    cleaned: List[Dict[str, str]] = []
    for item in examples:
        if not isinstance(item, dict):
            continue
        q = item.get("question") or item.get("soal") or item.get("pertanyaan")
        a = item.get("answer") or item.get("jawaban") or item.get("response")
        if q and a:
            cleaned.append({"question": str(q).strip(), "answer": str(a).strip()})

    if not cleaned:
        raise ValueError("Tidak ada contoh few-shot valid di file.")
    return cleaned


def load_questions(path: str | Path, start: int = 1, end: int = 30) -> List[Dict[str, Any]]:
    raw = read_json(Path(path))

    if isinstance(raw, dict):
        data = raw.get("questions") or raw.get("data")
        if data is None and all(isinstance(v, dict) for v in raw.values()):
            data = list(raw.values())
    else:
        data = raw

    if not isinstance(data, list):
        raise ValueError("Format soal harus list, atau dict dengan key 'questions'/'data'.")

    questions: List[Dict[str, Any]] = []
    for idx, item in enumerate(data, start=1):
        if isinstance(item, str):
            nomor, soal, meta = idx, item, {}
        elif isinstance(item, dict):
            nomor = item.get("nomor") or item.get("no") or item.get("id") or item.get("number") or idx
            soal = (
                item.get("soal")
                or item.get("question")
                or item.get("pertanyaan")
                or item.get("text")
                or item.get("query")
            )
            meta = {
                k: v
                for k, v in item.items()
                if k not in {"soal", "question", "pertanyaan", "text", "query"}
            }
        else:
            continue

        try:
            nomor = int(nomor)
        except Exception:
            nomor = idx

        if soal and start <= nomor <= end:
            questions.append({"nomor": nomor, "soal": str(soal).strip(), "meta": meta})

    questions.sort(key=lambda x: x["nomor"])
    if not questions:
        raise ValueError(f"Tidak ada soal pada rentang {start}-{end}.")
    return questions


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT ENGINEERING BUILDERS (pls-pe)
# ─────────────────────────────────────────────────────────────────────────────

def build_zero_shot_prompt(question: str, context: str) -> str:
    return f"""Anda adalah sistem penjawab soal Computational Thinking berbahasa Indonesia.

Gunakan konteks retrieval berikut sebagai sumber utama.
Jika konteks tidak memuat informasi yang cukup, jawab berdasarkan penalaran yang relevan, tetapi jangan membuat klaim yang tidak didukung.

KONTEKS RETRIEVAL:
{context}

SOAL:
{question}

TUGAS:
Jawab soal secara langsung, jelas, akademik, dan sesuai konteks.
Jangan menambahkan pertanyaan lanjutan.
Jangan menyebut bahwa Anda adalah AI.

JAWABAN:"""


def build_few_shot_prompt(
    question: str,
    context: str,
    examples: Optional[List[Dict[str, str]]] = None,
) -> str:
    active_examples = examples or DEFAULT_FEWSHOT_EXAMPLES
    ex_blocks = [
        f"Contoh {i}\nSoal:\n{ex['question']}\n\nJawaban:\n{ex['answer']}"
        for i, ex in enumerate(active_examples, start=1)
    ]
    examples_text = "\n\n".join(ex_blocks)
    return f"""Anda adalah sistem penjawab soal Computational Thinking berbahasa Indonesia.

Gunakan konteks retrieval berikut sebagai sumber utama.
Perhatikan pola jawaban pada contoh-contoh berikut, lalu jawab soal target dengan gaya yang serupa.

KONTEKS RETRIEVAL:
{context}

CONTOH FEW-SHOT:
{examples_text}

SOAL TARGET:
{question}

TUGAS:
Jawab soal target secara langsung, jelas, akademik, dan sesuai konteks.
Jangan menambahkan pertanyaan lanjutan.
Jangan menyebut bahwa Anda adalah AI.

JAWABAN:"""


def build_cot_prompt(question: str, context: str) -> str:
    return f"""Anda adalah sistem penjawab soal Computational Thinking berbahasa Indonesia.

Gunakan konteks retrieval berikut sebagai sumber utama.
Soal Computational Thinking sering membutuhkan penalaran bertahap, seperti dekomposisi, abstraksi, pengenalan pola, atau perancangan algoritme.

KONTEKS RETRIEVAL:
{context}

SOAL:
{question}

TUGAS:
Uraikan penalaran secara bertahap sebelum memberikan jawaban akhir.
Gunakan struktur berikut:
1. Analisis singkat soal
2. Langkah penyelesaian
3. Jawaban akhir

Pastikan jawaban akhir eksplisit dan tidak menambahkan pertanyaan lanjutan.
Jangan menyebut bahwa Anda adalah AI.

JAWABAN:"""


def build_pe_prompt(
    strategy: str,
    question: str,
    context: str,
    examples: Optional[List[Dict[str, str]]] = None,
) -> str:
    norm = strategy.strip().lower()
    if norm == "zero-shot":
        return build_zero_shot_prompt(question, context)
    if norm == "few-shot":
        return build_few_shot_prompt(question, context, examples)
    if norm == "cot":
        return build_cot_prompt(question, context)
    raise ValueError(f"Strategi prompt engineering tidak dikenal: {strategy}")


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE TUTOR PROMPTS (pls-rag)
# ─────────────────────────────────────────────────────────────────────────────

def build_adaptive_tutor_prompt(
    message: str,
    context: str,
    history_txt: str,
    label: str,
    cognitive_code: str,
    cognitive_profile: str = "",
) -> str:
    cognitive_guidance = (
        f"\n\nPROFIL PEDAGOGI MAHASISWA ({cognitive_code}):\n{cognitive_profile}"
        if cognitive_profile
        else ""
    )
    check_understanding_lead = (
        "Di akhir penjelasan, kamu WAJIB menambahkan kalimat penutup untuk memicu evaluasi mandiri. "
        "Gunakan pola: 'Untuk memastikan kamu memahami konsep [Topik] ini, coba jelaskan dengan bahasamu sendiri "
        "bagaimana cara kerja [Bagian Spesifik], atau jawab pertanyaan studi kasus yang akan saya berikan di bawah ini.'"
    )

    if is_code_like(message):
        return f"""Kamu adalah tutor Computational Thinking untuk mahasiswa universitas di Indonesia.
Tipe kognitif mahasiswa: {label}{cognitive_guidance}

Riwayat percakapan:
{history_txt}

Materi referensi (konten):
{context}

Pertanyaan mahasiswa (berupa kode):
{message}

INSTRUKSI WAJIB:
- Jawaban hanya boleh berasal dari materi referensi.
- Jangan menambahkan informasi dari pengetahuan umum.
- Gunakan istilah persis seperti materi.
- Jika materi menyebut daftar, tampilkan sesuai urutan materi.
- Analisis kode secara bertahap sesuai gaya kognitif mahasiswa.
- Jangan langsung memberikan jawaban final — arahkan mahasiswa untuk berpikir.
- Penjelasan 4 poin/paragraf pendek. Padat dan langsung ke inti.
- Gunakan \\(...\\) untuk matematika inline dan \\[...\\] untuk persamaan blok.
- {check_understanding_lead}
- JANGAN tambahkan pertanyaan di akhir — pertanyaan lanjutan akan dibuat terpisah."""

    return f"""Kamu adalah tutor untuk mahasiswa universitas di Indonesia.
Tipe kognitif mahasiswa: {label}{cognitive_guidance}

Riwayat percakapan:
{history_txt}

Materi referensi (konten):
{context}

Pertanyaan mahasiswa:
{message}

INSTRUKSI WAJIB:
- Jawaban hanya boleh berasal dari materi referensi.
- Jangan menambahkan informasi dari pengetahuan umum.
- Gunakan istilah persis seperti materi.
- Jika materi menyebut daftar, tampilkan sesuai urutan materi.
- Jelaskan konsep sesuai gaya kognitif mahasiswa ({label}).
- Gunakan contoh konkret yang relevan dengan konteks Indonesia.
- Jangan langsung memberikan jawaban final — bantu mahasiswa memahami konsep.
- Penjelasan 4 poin/paragraf pendek. Padat dan langsung ke inti.
- Gunakan \\(...\\) untuk matematika inline dan \\[...\\] untuk persamaan blok.
- {check_understanding_lead}
- JANGAN tambahkan pertanyaan di akhir — pertanyaan lanjutan akan dibuat terpisah."""


def build_strict_eval_prompt(
    answer: str,
    correct_answer: str,
    active_question: str,
    context: str,
    history_txt: str,
    label: str,
) -> str:
    if active_question and active_question.strip():
        evaluation_scope = f"""PERTANYAAN YANG SEDANG DIJAWAB:
{active_question}

KONTEKS MATERI (penjelasan tutor sebelumnya):
{correct_answer[:800]}"""
        task_instruction = """TUGAS PENILAIAN:
1. Fokus pada pertanyaan yang sedang dijawab di atas — BUKAN penjelasan tutor secara keseluruhan.
2. Hitung atau verifikasi kebenaran jawaban mahasiswa terhadap pertanyaan tersebut.
3. Untuk soal numerik/matematis: periksa apakah hasil akhirnya benar secara matematis.
4. Untuk soal konseptual: periksa apakah jawaban mencakup poin utama yang ditanyakan.
5. JANGAN menolak jawaban benar hanya karena singkat atau tidak menjelaskan proses."""
    else:
        evaluation_scope = f"""KUNCI / REFERENSI (penjelasan tutor):
{correct_answer[:800]}"""
        task_instruction = """TUGAS PENILAIAN:
1. Bandingkan jawaban mahasiswa dengan penjelasan tutor secara konseptual.
2. Jawaban BENAR jika mencakup konsep utama, meskipun dengan kata berbeda.
3. Jawaban SALAH jika konsep utama hilang, keliru, atau tidak relevan.
4. Jangan anggap benar hanya karena terdengar logis — harus sesuai kunci."""

    return f"""Kamu adalah penilai jawaban yang ketat dan objektif untuk tutor universitas di Indonesia.

Tipe kognitif mahasiswa: {label}

Materi referensi (konten):
{context}

Riwayat percakapan:
{history_txt}

---
{evaluation_scope}

JAWABAN MAHASISWA:
{answer}
---

{task_instruction}

Tulis penjelasan singkat penilaian (3-4 kalimat), lalu pada baris terakhir tulis TEPAT salah satu:
HASIL: BENAR
HASIL: SALAH"""


def parse_strict_eval_response(raw: str) -> Tuple[bool, str]:
    match = re.search(r"HASIL:\s*(BENAR|SALAH)", raw or "", re.IGNORECASE)
    if match:
        is_correct = match.group(1).upper() == "BENAR"
        reasoning = re.sub(r"HASIL:\s*(BENAR|SALAH)", "", raw, flags=re.IGNORECASE).strip()
        return is_correct, reasoning
    return False, (raw or "").strip()


def build_followup_prompt(tutor_reply: str, context: str, label: str) -> str:
    return f"""Kamu adalah tutor universitas di Indonesia yang sedang merancang soal latihan teknikal.

Tipe kognitif mahasiswa: {label}

Topik yang baru dijelaskan:
{tutor_reply[:600]}

Materi referensi:
{context}

TUGAS:
Buat SATU pertanyaan lanjutan berbentuk studi kasus teknikal singkat.
Pertanyaan harus:
- Berbasis skenario nyata atau penerapan konkret (bukan definisi ulang konsep).
- Mendorong mahasiswa menerapkan konsep yang baru dipelajari pada situasi spesifik.
- Cukup spesifik sehingga ada jawaban yang benar/salah secara teknikal.
- Singkat: maksimal 3 kalimat total (skenario + pertanyaan).
- Diakhiri tanda tanya (?).

Contoh format yang BAIK:
"Sebuah array berisi [5, 3, 8, 1, 9, 2] dan kamu diminta mengurutkannya menggunakan Bubble Sort. Pada iterasi pertama, elemen mana yang akan berpindah posisi, dan mengapa?"

Contoh format yang BURUK (terlalu konseptual):
"Apa perbedaan antara Bubble Sort dan Selection Sort?"

Tulis HANYA pertanyaannya, tanpa penjelasan tambahan."""


def get_scaffold_level(wrong_count: int) -> Tuple[str, str]:
    return SCAFFOLD_LEVELS.get(wrong_count, DEFAULT_SCAFFOLD)


def build_scaffolding_feedback_prompt(
    answer: str,
    correct_answer: str,
    evaluation_reasoning: str,
    hint_level: str,
    feedback_instruction: str,
    context: str,
    history_txt: str,
    label: str,
    cognitive_code: str,
    cognitive_profile: str = "",
) -> str:
    cognitive_guidance = (
        f"\n\nPROFIL PEDAGOGI MAHASISWA ({cognitive_code}):\n{cognitive_profile}"
        if cognitive_profile
        else ""
    )
    return f"""Kamu adalah tutor universitas di Indonesia.
Tipe kognitif mahasiswa: {label}{cognitive_guidance}

Materi referensi (konten):
{context}

Riwayat percakapan:
{history_txt}

Mahasiswa menjawab dengan SALAH. Jawaban mereka:
"{answer}"

Kunci jawaban (JANGAN ungkapkan langsung):
"{correct_answer}"

Penilaian sistem:
{evaluation_reasoning}

Level bantuan saat ini: {hint_level}
Instruksi umpan balik: {feedback_instruction}

Gunakan \\(...\\) untuk matematika inline dan \\[...\\] untuk persamaan blok.
JANGAN tambahkan pertanyaan di akhir — pertanyaan lanjutan akan dibuat terpisah."""
