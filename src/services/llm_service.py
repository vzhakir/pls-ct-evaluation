"""
src/services/llm_service.py — Layanan LLM Hybrid Terpusat.

Menyatukan logika pemanggilan LLM dari pls-rag/api.py, pls-pe/ollamaapi.py,
dan pls-pe/test.py dengan urutan fallback aman:
  OpenRouter -> ChatAnywhere -> Ollama lokal.

Perbaikan dari versi sebelumnya:
- Tidak melakukan network health check saat module di-import.
- Memperbaiki bug NoneType ketika client_ca tidak dikonfigurasi.
- Menyediakan satu antarmuka bersih untuk Tutor, RAG Evaluator, dan PE Evaluator.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import OpenAI

from config.settings import Settings, get_settings
from src.core.latex import normalize_latex

DEFAULT_TUTOR_SYSTEM_PROMPT = (
    "Kamu adalah tutor pendidikan tinggi di Indonesia. "
    "Selalu jawab dalam Bahasa Indonesia yang jelas dan akademis. "
    "Untuk persamaan matematika, SELALU gunakan format LaTeX MathJax: "
    "inline dengan \\(...\\) dan blok persamaan dengan \\[...\\]. "
    "JANGAN gunakan $...$ atau $$...$$. "
    "JANGAN gunakan [...] sebagai pengganti \\[...\\]."
)

DEFAULT_PE_SYSTEM_PROMPT = (
    "Anda menjawab soal Computational Thinking dalam Bahasa Indonesia. "
    "Jawaban harus jelas, akademik, dan berfokus pada soal."
)


class LLMService:
    """Layanan pemanggilan LLM Hybrid (OpenRouter, ChatAnywhere, Ollama)."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.client_or: Optional[OpenAI] = (
            OpenAI(api_key=self.settings.or_api_key, base_url=self.settings.or_api_base)
            if self.settings.or_api_key
            else None
        )
        self.client_ca: Optional[OpenAI] = (
            OpenAI(api_key=self.settings.ca_api_key, base_url=self.settings.ca_api_base)
            if self.settings.ca_api_key
            else None
        )
        self.client_ollama: OpenAI = OpenAI(
            api_key="ollama",
            base_url=self.settings.ollama_base,
        )

    def is_openrouter_available(self, timeout: float = 3.0) -> bool:
        if self.settings.test_mode or not self.settings.or_api_key or self.client_or is None:
            return False
        try:
            with httpx.Client(timeout=timeout) as check_client:
                resp = check_client.get(
                    f"{self.settings.or_api_base}/models",
                    headers={"Authorization": f"Bearer {self.settings.or_api_key}"},
                )
                return resp.status_code == 200
        except Exception:
            return False

    def is_chatanywhere_available(self, timeout: float = 3.0) -> bool:
        if self.settings.test_mode or not self.settings.ca_api_key or self.client_ca is None:
            return False
        try:
            with httpx.Client(timeout=timeout) as check_client:
                resp = check_client.get(
                    f"{self.settings.ca_api_base}/models",
                    headers={"Authorization": f"Bearer {self.settings.ca_api_key}"},
                )
                return resp.status_code == 200
        except Exception:
            return False

    def detect_active_mode(self) -> str:
        if self.settings.test_mode:
            return "OLLAMA (Testing)"
        if self.is_openrouter_available():
            return "OPENROUTER (Produksi)"
        if self.is_chatanywhere_available():
            return "CHATANYWHERE (Produksi)"
        return "OLLAMA (Fallback)"

    def _select_initial_provider(
        self,
        model_override: Optional[str] = None,
    ) -> Tuple[OpenAI, str, str]:
        if self.is_openrouter_available() and self.client_or is not None:
            return (
                self.client_or,
                model_override or self.settings.or_model or "google/gemma-3-27b-it",
                "[OPENROUTER]",
            )
        if self.is_chatanywhere_available() and self.client_ca is not None:
            return (
                self.client_ca,
                model_override or self.settings.ca_model or "gpt-3.5-turbo",
                "[GPT-CA]",
            )
        return (
            self.client_ollama,
            model_override or self.settings.ollama_model,
            "[OLLAMA]",
        )

    def _next_fallback_provider(self, current_client: OpenAI) -> Tuple[OpenAI, str, str]:
        if current_client is self.client_or:
            if self.client_ca is not None:
                return (
                    self.client_ca,
                    self.settings.ca_model or "gpt-3.5-turbo",
                    "[GPT-CA]",
                )
            return self.client_ollama, self.settings.ollama_model, "[OLLAMA]"
        return self.client_ollama, self.settings.ollama_model, "[OLLAMA]"

    def query_with_meta(
        self,
        prompt: str,
        *,
        system_prompt: str = DEFAULT_TUTOR_SYSTEM_PROMPT,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        retries: int = 2,
        delay: float = 1.0,
        model_override: Optional[str] = None,
        normalize_output_latex: bool = True,
    ) -> Tuple[str, str]:
        """Kirim prompt ke LLM aktif dan kembalikan (jawaban, model_yang_dipakai)."""
        active_client, active_model, tag = self._select_initial_provider(model_override)

        for attempt in range(max(1, retries)):
            try:
                kwargs: Dict[str, Any] = {
                    "model": active_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": temperature,
                }
                if max_tokens is not None and max_tokens > 0:
                    kwargs["max_tokens"] = max_tokens
                if active_client is self.client_or:
                    kwargs["extra_headers"] = {
                        "HTTP-Referer": f"http://{self.settings.host}:{self.settings.port}",
                        "X-Title": "CSIPBLLM-Integrated",
                    }

                resp = active_client.chat.completions.create(**kwargs)
                raw = (resp.choices[0].message.content or "").strip()
                output = normalize_latex(raw) if normalize_output_latex else raw
                return output, active_model
            except Exception as exc:
                print(f"{tag} Percobaan {attempt + 1} gagal: {exc}")
                active_client, active_model, tag = self._next_fallback_provider(active_client)
                if attempt + 1 < retries and delay > 0:
                    time.sleep(delay)

        return (
            "[ERROR] Semua layanan LLM (OpenRouter, ChatAnywhere & Ollama) tidak tersedia.",
            "none",
        )

    def query(
        self,
        prompt: str,
        *,
        system_prompt: str = DEFAULT_TUTOR_SYSTEM_PROMPT,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        retries: int = 2,
        delay: float = 1.0,
        model_override: Optional[str] = None,
        normalize_output_latex: bool = True,
    ) -> str:
        text, _ = self.query_with_meta(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            delay=delay,
            model_override=model_override,
            normalize_output_latex=normalize_output_latex,
        )
        return text

    def chat_completion_direct(
        self,
        messages: List[Dict[str, str]],
        *,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        timeout: int = 300,
    ) -> str:
        """
        Pemanggilan langsung ke endpoint OpenAI-compatible tertentu.
        Digunakan oleh modul evaluasi Prompt Engineering & RAG Judge/Baseline.
        """
        if base_url and api_key:
            client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
            model = model_name or self.settings.ollama_model
            is_or = (provider or "").lower() == "openrouter" or "openrouter.ai" in base_url
        elif (provider or "").lower() == "openrouter" and self.client_or is not None:
            client = self.client_or
            model = model_name or self.settings.or_model
            is_or = True
        elif (provider or "").lower() == "chatanywhere" and self.client_ca is not None:
            client = self.client_ca
            model = model_name or self.settings.ca_model
            is_or = False
        elif (provider or "").lower() == "ollama":
            client = self.client_ollama
            model = model_name or self.settings.ollama_model
            is_or = False
        else:
            client, default_model, _ = self._select_initial_provider(model_name)
            model = model_name or default_model
            is_or = client is self.client_or

        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None and max_tokens > 0:
            kwargs["max_tokens"] = max_tokens
        if is_or:
            kwargs["extra_headers"] = {
                "HTTP-Referer": f"http://{self.settings.host}:{self.settings.port}",
                "X-Title": "CSIPBLLM-Integrated",
            }

        resp = client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()
