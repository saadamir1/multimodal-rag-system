# Terminal trace

## 22 Dec 2026

- Cloned `saadamir1/multimodal-rag-system` to `D:\MYAPPS\multimodal-rag-system`.
- C: has ~2 GB free. Venv, pip cache, and Hugging Face cache stay on D:.
- Next: create `.venv` on D:, install, pytest, seed/ingest/eval.
- Full `pip install -r requirements.txt` stalled on a slow PyPI download. Recreated `.venv` with system site packages, reused local PyMuPDF 2.3, installed `rank-bm25`.
- `pytest -q`: 8 passed.
- `mmrag seed` / `ingest` / `eval`: 5 PDFs, 14 chunks, Recall@5 1.000, refusal 1.000.

## 22 Dec 2026 — NIST corpus

- Downloaded NIST PDFs to `D:\temp\rag-pdfs`, copied into `data/public`.
- Reindexed public corpus. Last ingest: 3 PDFs, 1,451 chunks.
- `pytest -q`: 13 passed.
- BM25 eval: document Recall@5 1.000, span hit@5 0.833, answer contains 0.611, refusal 1.000.
- Dense / CLIP / rerank left off because MiniLM is not installed in this venv.
- Recheck with `MMRAG_USE_CLIP=0` and `MMRAG_USE_RERANK=0`: span 15 of 18, contains 11 of 18, kind 15 of 18, refusal 3 of 3.
- `pytest -q`: 13 passed.

## 23 Dec 2026

- MiniLM, CLIP, and cross-encoder caches live under `D:\MYAPPS\caches\huggingface`.
- CLIP `pytorch_model.bin` is 605247071 bytes.
- First CLIP load failed: transformers 5.13 returns `BaseModelOutputWithPooling`. Fixed by reading `pooler_output`.
- Hybrid eval with dense, CLIP, and rerank loaded: span 18 of 18, contains 14 of 18, citation 0.880, kind 16 of 18, refusal 3 of 3.

## 24 Dec 2026 — ask UI

- Added `src/mmrag/web/index.html` and `GET /`.
- Serve stays `python -m mmrag.cli serve` on 127.0.0.1:8088.
- No retrain. Gold scores unchanged.
- `pytest -q`: 14 passed.

## 24 Dec 2026 — research desk UI

- Restyled `src/mmrag/web/index.html` as a paper research desk.
- FastAPI reads the file on each GET. No serve restart needed.
