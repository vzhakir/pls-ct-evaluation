"""src/core/io_utils.py — Utilitas baca/tulis file JSON dan sanitasi nama."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def safe_name(name: str) -> str:
    """Ubah nama model/file menjadi string aman untuk filesystem."""
    cleaned = re.sub(r"[^\w\-.]+", "_", str(name).strip(), flags=re.UNICODE)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_") or "model"


def read_json(path: Path | str) -> Any:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def write_json(path: Path | str, data: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
