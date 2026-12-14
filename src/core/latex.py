"""
src/core/latex.py — Normalisasi LaTeX MathJax & Deteksi Kode.

Menstandarkan notasi matematika dari respons LLM ke format MathJax (`\\(...\\)` dan `\\[...\\]`)
serta mendeteksi apakah pertanyaan mahasiswa mengandung potongan kode.
"""

from __future__ import annotations

import re
from typing import List

LATEX_CMD_PATTERN = (
    r"\\(?:frac|int|sum|prod|lim|sqrt|left|right|begin|end|"
    r"alpha|beta|gamma|delta|theta|lambda|mu|sigma|omega|pi|infty|"
    r"partial|nabla|cdot|times|div|pm|leq|geq|neq|approx|equiv|in|"
    r"subset|cup|cap|forall|exists|mathbb|mathbf|mathrm|text|"
    r"overline|underline|hat|vec|bar|dot|ddot|tilde)"
)

CODE_REGEX = re.compile(
    r"```[\s\S]*?```|(\bfor\b|\bwhile\b|\bif\b|\bdef\b|\bprint\b|\breturn\b|;|==)"
)


def is_code_like(text: str) -> bool:
    """Deteksi apakah teks pertanyaan mengandung sintaks atau blok kode."""
    return bool(CODE_REGEX.search(text or ""))


def normalize_latex(text: str) -> str:
    """Normalisasi notasi LaTeX ($...$, $$...$$, [ \\cmd... ]) ke format MathJax."""
    if not text:
        return text

    code_blocks: List[str] = []

    def stash_code(match: re.Match) -> str:
        code_blocks.append(match.group(0))
        return f"\x00CODE{len(code_blocks) - 1}\x00"

    text = re.sub(r"```[\s\S]*?```|`[^`]+`", stash_code, text)

    # $$ ... $$ -> \[ ... \]
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: r"\[" + m.group(1) + r"\]", text, flags=re.DOTALL)

    # $ ... $ (inline) -> \( ... \)
    text = re.sub(
        r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)",
        lambda m: r"\(" + m.group(1) + r"\)",
        text,
    )

    # [ \latexCmd... ] -> \[ ... \] (abaikan \[ ... \] yang sudah benar)
    text = re.sub(
        r"(?<!\\)(?<!\[)\[[\s\n]*(" + LATEX_CMD_PATTERN + r"[\s\S]*?)[\s\n]*(?<!\\)\](?!\])",
        lambda m: r"\[" + m.group(1) + r"\]",
        text,
    )

    for i, block in enumerate(code_blocks):
        text = text.replace(f"\x00CODE{i}\x00", block)

    return text
