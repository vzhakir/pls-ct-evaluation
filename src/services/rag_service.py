"""
src/services/rag_service.py — Layanan RAG & Korpus Materi Terpadu.

Mengelola korpus 106 file unik di data/materials/ dengan pemisahan peran:
  - retrieve_relevant_chunks() : hanya mencari pada materi konten (indeks global)
  - load_cognitive_profile()   : membaca profil pedagogi {CODE}.txt secara terpisah

Mendukung FAISS IndexFlatIP dengan fallback otomatis ke pencarian NumPy dot-product
apabila faiss-cpu tidak terinstal.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.settings import Settings, get_settings
from src.core.cognitive import VALID_COGNITIVE_TYPES
from src.services.embedding_service import EmbeddingService

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None  # type: ignore


class RAGService:
    """Mengelola pengindeksan materi konten, retrieval Top-K, dan profil kognitif."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        settings: Optional[Settings] = None,
        materials_dir: Optional[Path] = None,
    ):
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or EmbeddingService(settings=self.settings)
        self.materials_dir = Path(materials_dir) if materials_dir else self.settings.materials_dir

        self.global_chunks: List[Dict[str, Any]] = []
        self.global_faiss_index: Any = None
        self.global_loaded: bool = False

        self.cognitive_indices: Dict[str, Dict[str, Any]] = {}
        self.cognitive_loaded: Dict[str, bool] = {}

    @staticmethod
    def _build_faiss(chunks: List[Dict[str, Any]]) -> Any:
        if faiss is None or not chunks:
            return None
        mat = np.stack([c["embedding"] for c in chunks]).astype("float32")
        idx = faiss.IndexFlatIP(mat.shape[1])
        idx.add(mat)
        return idx

    def _embed_file(self, path: Path) -> List[Dict[str, Any]]:
        try:
            text = path.read_text(encoding="utf-8").strip()
        except Exception as exc:
            print(f"[RAG] Tidak bisa membaca {path}: {exc}")
            return []
        if not text:
            return []

        chunk_size = self.settings.rag_chunk_size
        out: List[Dict[str, Any]] = []
        for i, chunk in enumerate(text[j : j + chunk_size] for j in range(0, len(text), chunk_size)):
            try:
                emb = self.embedding_service.embed_normalized(chunk)
                out.append(
                    {
                        "embedding": emb,
                        "text": chunk,
                        "source": path.name,
                        "chunk_id": i,
                    }
                )
            except Exception as exc:
                print(f"[RAG] Error embedding {path.name}#{i}: {exc}")
                break
        return out

    def load_global_materials(self, force_reload: bool = False) -> int:
        if self.global_loaded and not force_reload:
            return len(self.global_chunks)
        if not self.materials_dir.is_dir():
            self.global_loaded = True
            return 0

        cog_set = set(VALID_COGNITIVE_TYPES)
        chunks: List[Dict[str, Any]] = []
        for root, _, files in os.walk(self.materials_dir):
            for fname in sorted(files):
                if not fname.lower().endswith((".txt", ".md")):
                    continue
                stem = os.path.splitext(fname)[0].upper()
                if any(stem == ct or stem.startswith(ct + "_") for ct in cog_set):
                    continue
                chunks.extend(self._embed_file(Path(root) / fname))

        self.global_chunks = chunks
        self.global_faiss_index = self._build_faiss(chunks)
        self.global_loaded = True
        return len(chunks)

    def load_cognitive_materials(self, code: str) -> int:
        code = code.strip().upper()
        if self.cognitive_loaded.get(code):
            return len(self.cognitive_indices.get(code, {}).get("chunks", []))
        if not self.materials_dir.is_dir():
            self.cognitive_loaded[code] = True
            return 0

        chunks: List[Dict[str, Any]] = []
        for root, _, files in os.walk(self.materials_dir):
            for fname in sorted(files):
                if not fname.lower().endswith((".txt", ".md")):
                    continue
                stem = os.path.splitext(fname)[0].upper()
                if stem == code or stem.startswith(code + "_"):
                    chunks.extend(self._embed_file(Path(root) / fname))

        self.cognitive_indices[code] = {
            "chunks": chunks,
            "faiss": self._build_faiss(chunks),
        }
        self.cognitive_loaded[code] = True
        return len(chunks)

    def load_cognitive_profile(self, code: str) -> str:
        """Membaca profil pedagogi dari {CODE}.txt secara terpisah dari RAG konten."""
        code = (code or "").strip().upper()
        path = self.materials_dir / f"{code}.txt"
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8").strip()
        except Exception as exc:
            print(f"[RAG] Tidak bisa membaca profil kognitif {code}: {exc}")
            return ""

    def retrieve_relevant_chunks(
        self,
        query: str,
        code: str = "1PAR",
        k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Ambil Top-K chunk materi konten dari indeks global."""
        top_k = k if k is not None else self.settings.rag_top_k
        self.load_global_materials()
        if not self.global_chunks:
            return []

        q_emb = self.embedding_service.embed_normalized(query)

        if self.global_faiss_index is not None:
            distances, indices = self.global_faiss_index.search(q_emb.reshape(1, -1), top_k)
            hits = [
                {
                    "text": self.global_chunks[int(i)]["text"],
                    "source": self.global_chunks[int(i)]["source"],
                    "score": float(score),
                }
                for i, score in zip(indices[0], distances[0])
                if i >= 0 and score > 0
            ]
        else:
            scores = [float(np.dot(q_emb, c["embedding"])) for c in self.global_chunks]
            hits = [
                {
                    "text": self.global_chunks[i]["text"],
                    "source": self.global_chunks[i]["source"],
                    "score": scores[i],
                }
                for i in np.argsort(scores)[::-1][:top_k]
                if scores[i] > 0
            ]

        seen = set()
        deduped: List[Dict[str, Any]] = []
        for hit in hits:
            key = (hit["source"], hit["text"][:80])
            if key not in seen:
                seen.add(key)
                deduped.append(hit)
        return deduped[:top_k]

    def format_context(self, chunks: List[Dict[str, Any]], include_score: bool = False) -> str:
        if not chunks:
            return "Tidak ada konteks materi relevan."
        max_chars = self.settings.rag_chunk_max_chars
        parts = []
        for idx, chunk in enumerate(chunks, start=1):
            text = str(chunk.get("text", "")).strip()[:max_chars]
            source = str(chunk.get("source", f"sumber_{idx}")).strip()
            if include_score:
                score = chunk.get("score", "")
                parts.append(f"[Konteks {idx} | sumber: {source} | skor: {score}]\n{text}")
            else:
                parts.append(f"[{source}]\n{text}")
        return "\n\n".join(parts)

    def status(self) -> Dict[str, Any]:
        cog_set = set(VALID_COGNITIVE_TYPES)
        material_files = (
            [f for f in self.materials_dir.iterdir() if f.is_file() and f.suffix.lower() in {".txt", ".md"}]
            if self.materials_dir.is_dir()
            else []
        )
        profile_files = [f for f in material_files if f.stem.upper() in cog_set]
        content_files = [f for f in material_files if f.stem.upper() not in cog_set]
        return {
            "materials_dir": str(self.materials_dir),
            "total_files": len(material_files),
            "cognitive_profile_files": len(profile_files),
            "content_material_files": len(content_files),
            "global_index_loaded": self.global_loaded,
            "indexed_chunks": len(self.global_chunks),
            "faiss_available": faiss is not None,
        }
