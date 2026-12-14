"""
src/core/cognitive.py — Definisi Tunggal Skema Kognitif & Learning Types.

Menyatukan skema 48 tipe kognitif ({1..6}{P|T}{A|G}{I|R}) dari pls-rag/pls-pe
dengan 8 Learning Types × 6 Mastery Level dari pls-rl.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

LEARNING_TYPES: List[str] = ["PAR", "TAR", "PAI", "TAI", "TGR", "TGI", "PGR", "PGI"]

VALID_COGNITIVE_TYPES: List[str] = [
    f"{n}{pt}{ag}{ir}"
    for n in ["1", "2", "3", "4", "5", "6"]
    for pt in ["P", "T"]
    for ag in ["A", "G"]
    for ir in ["I", "R"]
]

DEFAULT_COGNITIVE_TYPE: str = "1PAR"

MASTERY_LEVEL_SCORE: Dict[int, float] = {
    1: 0.15,  # <= 0.30       -> Pemula
    2: 0.40,  # 0.31 - 0.50   -> Pemahaman dasar
    3: 0.60,  # 0.51 - 0.70   -> Pemahaman menengah
    4: 0.75,  # 0.71 - 0.80   -> Pemahaman berkelanjutan
    5: 0.88,  # 0.81 - 0.94   -> Near mastery
    6: 0.97,  # >= 0.95       -> Mastery
}

MASTERY_LABELS: Dict[int, str] = {
    1: "Pemula",
    2: "Pemahaman dasar",
    3: "Pemahaman menengah",
    4: "Pemahaman berkelanjutan",
    5: "Near mastery",
    6: "Mastery",
}


def is_valid_cognitive_type(code: str) -> bool:
    return bool(code) and code.strip().upper() in VALID_COGNITIVE_TYPES


def cognitive_label(code: str) -> str:
    code = (code or "").strip().upper()
    if len(code) != 4 or code not in VALID_COGNITIVE_TYPES:
        return f"Tipe Kognitif {code}"
    pt = "Praktis" if code[1] == "P" else "Teoretis"
    ag = "Analitis" if code[2] == "A" else "Global"
    ir = "Individual" if code[3] == "I" else "Relasional"
    return f"Level {code[0]} — {pt}, {ag}, {ir} ({code})"


def score_to_mastery_level(score: float) -> int:
    """Konversi skor mastery mentah [0, 1] menjadi level integer 1..6."""
    if score <= 0.30:
        return 1
    if score <= 0.50:
        return 2
    if score <= 0.70:
        return 3
    if score <= 0.80:
        return 4
    if score <= 0.94:
        return 5
    return 6


def parse_mastery_code(code: str) -> Tuple[int, str]:
    """Parse kode mastery seperti '3PAR' atau '5TGI' menjadi (level, learning_type)."""
    normalized = (code or "").strip().upper()
    for lt in LEARNING_TYPES:
        if normalized.endswith(lt):
            level_str = normalized[: -len(lt)]
            try:
                level = int(level_str)
            except ValueError as exc:
                raise ValueError(f"Invalid mastery level in code '{code}'.") from exc
            if level not in MASTERY_LEVEL_SCORE:
                raise ValueError(f"Mastery level {level} out of range 1–6")
            return level, lt
    raise ValueError(
        f"Cannot parse mastery code '{code}'. "
        f"Expected format like '3PAR', '5TGI'. Valid types: {LEARNING_TYPES}"
    )


def extract_learning_type(code: str) -> str:
    """Ekstrak 3 huruf Learning Type dari kode kognitif ('3PAR' -> 'PAR', 'PAR' -> 'PAR')."""
    normalized = (code or "").strip().upper()
    if normalized in LEARNING_TYPES:
        return normalized
    _, lt = parse_mastery_code(normalized)
    return lt


def mastery_score_from_code(code: str) -> float:
    """Kembalikan skor numerik mastery [0, 1] dari kode seperti '4TAR'."""
    level, _ = parse_mastery_code(code)
    return MASTERY_LEVEL_SCORE[level]
