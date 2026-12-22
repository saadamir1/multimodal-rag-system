# Terminal trace

## 22 Dec 2026

- Cloned `saadamir1/multimodal-rag-system` to `D:\MYAPPS\multimodal-rag-system`.
- C: has ~2 GB free. Venv, pip cache, and Hugging Face cache stay on D:.
- Next: create `.venv` on D:, install, pytest, seed/ingest/eval.
- Full `pip install -r requirements.txt` stalled on a slow PyPI download. Recreated `.venv` with system site packages, reused local PyMuPDF 2.3, installed `rank-bm25`.
- `pytest -q`: 8 passed.
- `mmrag seed` / `ingest` / `eval`: 5 PDFs, 14 chunks, Recall@5 1.000, refusal 1.000.
