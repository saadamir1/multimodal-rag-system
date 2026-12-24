# Multimodal RAG

Cited question answering over real NIST PDFs. The index keeps **text, tables, figures, and captions**. Retrieval is hybrid. Answers carry `[source:chunk_id]`. Eval is a command, not a notebook screenshot.

The original CLIP + MiniLM experiment is still in [`notebooks/legacy-multimodal-rag.ipynb`](notebooks/legacy-multimodal-rag.ipynb). This repo keeps that stack and adds layout-aware ingest, hybrid fusion, and a gold harness.

## What it does

1. Download three public NIST PDFs, or ingest your own folder.
2. Chunk prose by heading, keep tables with headers and row facts, and keep figure captions.
3. Retrieve with **BM25**. Optional MiniLM dense vectors and CLIP image search fuse in with reciprocal rank fusion.
4. Rewrite short aliases (`AI RMF`, `CSF`, `CBRN`), boost rare tokens, and diversify hits with MMR.
5. Optionally rerank with a MiniLM cross-encoder.
6. Answer extractively and cite sources. Refuse when distinctive query terms are missing from the corpus.
7. Score document retrieval, **span hit@k**, answers, citations, and refusals separately.

Default answers need no API key. Set `MMRAG_LLM_URL` for an OpenAI-compatible generator. Bad citations fall back to the extractive answer.

## Why this shape

A 2026 RAG repo is judged on a real corpus, harder questions, and metrics that can fail. Document Recall@5 on three PDFs saturates. Span hit asks whether the gold fact is actually inside the top chunks.

Kept: hybrid search, table-aware chunks, citations, refusal, gold eval, original CLIP + MiniLM lanes.

Set aside: generated sample PDFs, ColPali, hosted vector DBs, and LLM-as-judge eval.

## Corpus

US government works. Credit NIST. Sources: [`data/public/SOURCES.md`](data/public/SOURCES.md).

| File | Document |
|---|---|
| `nist-ai-rmf-1.0.pdf` | AI RMF 1.0, NIST AI 100-1, 48 pages |
| `nist-csf-2.0.pdf` | CSF 2.0, NIST CSWP 29, 32 pages |
| `nist-ai-600-1.pdf` | Generative AI Profile, NIST AI 600-1, 64 pages |

Gold questions: [`eval/gold.jsonl`](eval/gold.jsonl). 21 items: paraphrase, text, table, figure, plus 3 out-of-corpus refusals.

## Quick start

```powershell
cd D:\MYAPPS\multimodal-rag-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "D:\MYAPPS\caches\pip"
$env:HF_HOME = "D:\MYAPPS\caches\huggingface"
pip install -r requirements.txt
pip install -e .
# optional MiniLM / CLIP / rerank:
# pip install -r requirements-ml.txt

python -m mmrag.cli seed
python -m mmrag.cli ingest
python -m mmrag.cli ask "Which Functions organize the CSF Core?"
python -m mmrag.cli eval
python -m mmrag.cli serve
```

Open `http://127.0.0.1:8088`. The page asks a question, shows the cited answer, and lists the top chunks.

API: `GET /`, `GET /health`, `POST /ingest`, `POST /ask`.

## Eval

Last local run: MiniLM + CLIP + cross-encoder rerank on. 3 PDFs, **1,451 chunks** (682 text, 709 table, 22 image, 38 caption). 21 gold questions.

| Check | Result | n |
|---|---|---|
| Document Recall@5 / MRR / nDCG@5 | 1.000 / 1.000 / 1.000 | 18 answerable |
| Span hit@5 | 18 of 18 (1.000) | 18 answerable |
| Answer contains gold fact | 14 of 18 (0.778) | 18 answerable |
| Citation precision | 0.880 | 18 answerable |
| Kind hit@5 | 16 of 18 (0.889) | 18 answerable |
| Refusal on out-of-corpus questions | 3 of 3 (1.000) | 3 |

Document recall is easy on a 3-PDF set. Span hit and answer contains are the stricter numbers. Extractive answering still misses some paraphrases. Earlier BM25-only run: span hit 15 of 18, answer contains 11 of 18.

`pytest -q`: 14 passed.

## Layout

```
src/mmrag/ingest     PDF parse + heading / table / caption chunks
src/mmrag/retrieve   BM25, dense, CLIP, rewrite, RRF, MMR, rerank
src/mmrag/generate   citations + extractive / optional LLM answer
src/mmrag/eval       Recall@k, span hit, MRR, nDCG, gold runner
eval/gold.jsonl      NIST questions + refusals
data/public/         NIST PDFs + source list
notebooks/           original CLIP + MiniLM notes
```

## Limits

- Measured numbers above are BM25-only on this NIST set, not a public leaderboard.
- CLIP and the cross-encoder download on first use. Set `MMRAG_USE_CLIP=0` or `MMRAG_USE_RERANK=0` to skip them.
- OCR needs Tesseract. Without it, figures are indexed by caption and CLIP.
- Hash embeddings are a fallback when MiniLM is not installed. BM25 still runs.
- CSF running headers carry the publication date. The date is kept on a publication metadata chunk, not on every page.

## License

MIT. Credit NIST for the public PDFs.
