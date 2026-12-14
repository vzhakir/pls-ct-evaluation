# PLS-CT Integrated — Personalized Learning System (RAG + Prompt Engineering + RL)

Proyek terpadu hasil penggabungan tiga folder penelitian CSIPBLLM Computational Thinking (**`pls-rag`**, **`pls-pe`**, dan **`pls-rl`**) menjadi satu aplikasi yang modular, bersih, terukur, dan memiliki satu entry point utama (`main.py`).

---

## Arsitektur & Struktur Direktori

```text
pls-integrated/
├── main.py                      # Single entry point CLI (serve | check | eval-rl | eval-pe | eval-rag)
├── requirements.txt             # Daftar dependensi terpadu
├── .env.example                 # Template konfigurasi environment
├── config/
│   └── settings.py              # Konfigurasi terpusat (.env, paths, LLM, RAG, RL, Evaluasi)
├── src/
│   ├── core/                    # Domain & utilitas bersama
│   │   ├── cognitive.py         # 48 tipe kognitif, 8 Learning Types, mastery level 1-6
│   │   ├── latex.py             # Normalisasi LaTeX MathJax & deteksi snippet kode
│   │   └── io_utils.py          # Utilitas JSON & sanitasi nama file
│   ├── services/                # Layanan bisnis inti (DRY, injectable)
│   │   ├── llm_service.py       # Hybrid LLM Client (OpenRouter -> ChatAnywhere -> Ollama)
│   │   ├── embedding_service.py # Embedding Client + in-memory cache
│   │   ├── rag_service.py       # FAISS (+ NumPy fallback) indexing, retrieval, profil kognitif
│   │   ├── prompt_service.py    # Strategi prompt: adaptive, zero-shot, few-shot, cot, eval, followup
│   │   └── session_service.py   # Manajemen histori sesi & ekspor JSON/CSV
│   ├── rl/                      # Modul Reinforcement Learning
│   │   ├── metrics.py           # Mastery (M), Performance (P), Engagement (E), Reward, Ridge MLR
│   │   ├── agent.py             # RLAgent (ε-greedy contextual bandit + seeding) & SessionRegistry
│   │   └── simulator.py         # Konsolidasi StudentSimulator & seluruh profil CT/kognitif
│   ├── api/                     # Backend REST API Terpadu (FastAPI)
│   │   ├── app.py               # FastAPI app factory & health endpoint
│   │   ├── container.py         # Dependency injection container
│   │   ├── schemas.py           # Pydantic request/response schemas
│   │   └── routes/
│   │       ├── tutor.py         # /, /cognitive-types, /chat, /evaluate, /history, /download-history
│   │       ├── rag.py           # /retrieve, /rag/status
│   │       ├── prompt_engineering.py # /pe/strategies, /pe/generate
│   │       └── rl.py            # /rl/profiles, /rl/session, /rl/select, /rl/record, /rl/evaluate, /rl/simulate
│   └── evaluation/              # Suite evaluasi terpadu
│       ├── rag_evaluator.py     # RAG v6 (Proxy P@K/R@K, RAGAS, SelfCheckGPT, MT-Bench, No-RAG)
│       ├── pe_evaluator.py      # Prompt Engineering batch evaluator (HTTP /retrieve atau --direct-rag)
│       └── rl_evaluator.py      # RL evaluator (KT-AUC, Reward Decomposition, OPE-DR) + benchmark runner
├── frontend/                    # Web UI terpadu (HTML/CSS/JS + MathJax + marked.js)
├── data/
│   ├── materials/               # 106 file unik gabungan (48 profil kognitif + 58 materi konten CT)
│   └── datasets/                # soal_ct.json (30 soal) & rag_test_cases.py (75 test cases)
├── outputs/                     # Hasil runtime & evaluasi (history_logs, rag_eval, pe_eval, rl_eval)
└── tests/                       # Unit & integration tests (pytest)
```

---

## Panduan Instalasi & Konfigurasi

### 1. Instal Dependensi (Python 3.11+)

Masuk ke folder `pls-integrated/` lalu jalankan:

```powershell
cd pls-integrated
py -m pip install -r requirements.txt
```

> Catatan: Apabila `faiss-cpu` tidak tersedia pada platform tertentu, `RAGService` otomatis menggunakan fallback NumPy dot-product tanpa mengurangi kompatibilitas API.

### 2. Konfigurasi `.env`

Salin `.env.example` menjadi `.env`:

```powershell
Copy-Item .env.example .env
```

Isi API key sesuai provider LLM yang ingin dipakai (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, atau biarkan kosong dengan `TEST_MODE=true` untuk memakai Ollama lokal di `http://localhost:11434/v1`).

---

## Cara Menjalankan Aplikasi

Semua fitur dijalankan melalui **satu entry point utama `main.py`**:

### 1. Cek Kesehatan Sistem & Korpus
```powershell
py main.py check
```

### 2. Menjalankan Web UI & Unified Backend Server
```powershell
py main.py serve
```
- Web UI: `http://127.0.0.1:8000`
- Dokumentasi API Interaktif (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 3. Menjalankan Evaluasi RL (Simulasi + KT-AUC, Reward Decomposition, OPE-DR)
```powershell
# Smoke test cepat (1 profil, 20 soal)
py main.py eval-rl --smoke

# Benchmark penuh (8 profil CT × 50 soal)
py main.py eval-rl --questions 50
```

### 4. Menjalankan Evaluasi Prompt Engineering (`zero-shot`, `few-shot`, `cot`)
```powershell
# Inisialisasi struktur folder output saja
py main.py eval-pe --model-name "llama3.1:8b" --init-folders-only

# Menjalankan evaluasi menggunakan endpoint /retrieve server (atau tambah --direct-rag tanpa server)
py main.py eval-pe --model-name "llama3.1:8b" --strategies all --direct-rag --save-prompts --save-json
```

### 5. Menjalankan Evaluasi RAG v6
Pastikan server berjalan (`py main.py serve`), lalu jalankan:
```powershell
# Single batch (soal 1-25)
py main.py eval-rag --batch-start 1 --batch-end 25

# Auto 3 batch (1-75) + No-RAG baseline
py main.py eval-rag --auto-batches --run-norag
```

### 6. Menjalankan Pengujian Otomatis (`pytest`)
```powershell
py -m pytest -v
```
