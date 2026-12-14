"""
src/services/session_service.py — Manajemen Riwayat Percakapan & Persistensi.

Menyediakan penyimpanan riwayat percakapan per sesi yang ringan dan kompatibel
dengan antarmuka LangChain ChatMessageHistory tanpa memaksa instalasi langchain_community.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import Settings, get_settings


@dataclass
class ChatMessage:
    type: str  # "human" | "ai"
    content: str


class InMemoryChatHistory:
    """Drop-in replacement ringan untuk ChatMessageHistory."""

    def __init__(self) -> None:
        self.messages: List[ChatMessage] = []

    def add_user_message(self, content: str) -> None:
        self.messages.append(ChatMessage(type="human", content=content))

    def add_ai_message(self, content: str) -> None:
        self.messages.append(ChatMessage(type="ai", content=content))

    def clear(self) -> None:
        self.messages.clear()


class SessionService:
    """Mengelola histori pesan per sesi serta ekspor JSON/CSV."""

    HISTORY_FILE_BASE = "conversation_log"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        history_dir: Optional[Path] = None,
    ):
        self.settings = settings or get_settings()
        self.history_dir = Path(history_dir) if history_dir else self.settings.history_dir
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.history_dir / f"{self.HISTORY_FILE_BASE}.json"
        self.csv_path = self.history_dir / f"{self.HISTORY_FILE_BASE}.csv"

        self._sessions: Dict[str, InMemoryChatHistory] = {}
        self.conversation_history: List[Dict[str, Any]] = []

    def get_session_history(self, session_id: str) -> InMemoryChatHistory:
        if session_id not in self._sessions:
            self._sessions[session_id] = InMemoryChatHistory()
        return self._sessions[session_id]

    def format_history_as_text(
        self,
        history: InMemoryChatHistory,
        max_chars: Optional[int] = None,
    ) -> str:
        limit = max_chars if max_chars is not None else self.settings.max_history_chars
        if not getattr(history, "messages", None):
            return "Tidak ada riwayat sebelumnya."
        lines = []
        for msg in history.messages:
            role = getattr(msg, "type", "unknown")
            content = getattr(msg, "content", "")
            prefix = "[Mahasiswa]" if role == "human" else "[Tutor]" if role == "ai" else "[Riwayat]"
            lines.append(f"{prefix} {content}")
        text = "\n".join(lines)
        return text if len(text) <= limit else "...\n" + text[-limit:]

    def append_record(self, record: Dict[str, Any], persist: bool = True) -> None:
        self.conversation_history.append(record)
        if persist:
            self.save_to_disk()

    def save_to_disk(self) -> None:
        if not self.conversation_history:
            return
        self.json_path.write_text(
            json.dumps(self.conversation_history, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )
        # Gabungkan seluruh keys agar perubahan schema tidak menyebabkan DictWriter gagal
        fieldnames: List[str] = []
        for row in self.conversation_history:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)

        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.conversation_history:
                writer.writerow(
                    {
                        k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()
                    }
                )

    def format_all_as_txt(self) -> str:
        lines: List[str] = []
        for i, conv in enumerate(self.conversation_history, 1):
            lines.extend(
                [
                    f"[Percakapan {i}]",
                    f"Sesi            : {conv.get('session_id', '-')}",
                    f"Profil Kognitif : {conv.get('cognitive', '-')}",
                    f"Strategi Prompt : {conv.get('prompt_strategy', 'adaptive')}",
                    f"Pertanyaan      : {conv.get('user_message', '')}",
                    f"Jawaban         :\n{conv.get('reply', '')}",
                    "-" * 60,
                ]
            )
        return "\n".join(lines)
