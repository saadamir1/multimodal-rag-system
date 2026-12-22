# Multimodal RAG

PDF question answering over **text, tables, and images**. Retrieval is hybrid. Answers carry citations. Eval is a first-class command, not a notebook screenshot.

This is a rebuild of the earlier assignment notebook, which still lives in [`notebooks/assignment-multimodal-rag.ipynb`](notebooks/assignment-multimodal-rag.ipynb).

## What it does

1. Parse a folder of PDFs with PyMuPDF.
2. Keep three chunk types: prose, tables with headers repeated, and figures.
3. Retrieve with **BM25 + dense vectors**, fused by reciprocal rank fusion.
4. Optionally rerank with a MiniLM cross-encoder, and search figures with CLIP.
5. Answer from the retrieved chunks and cite `[source:chunk_id]`.
6. Refuse when the top hit does not share enough content words with the question.
7. Score retrieval (`Recall@k`, `MRR`, `nDCG@k`) separately from answers.

Default answers are extractive, so the repo runs without an API key. Set `MMRAG_LLM_URL` to an OpenAI-compatible chat endpoint if you want a generator. Bad citations fall back to the extractive answer.

## Why this shape

Production RAG in 2026 is usually: layout-aware ingest → hybrid retrieve → rerank → cited answer → eval. Dense-only search misses exact figures. A fluent answer can hide a retrieval miss, so retrieval and generation are scored apart.

Kept for this repo: hybrid search, table-aware chunks, citations, refusal, gold eval.

Set aside: ColPali page retrieval, hosted vector DBs, and LLM-as-judge eval. Those need heavier models or paid APIs. The original CLIP + MiniLM idea stays, as optional lanes.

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
python -m mmrag.cli ask "What was Northline Water revenue in 2024?"
python -m mmrag.cli eval
python -m mmrag.cli serve
```

API: `GET /health`, `POST /ingest`, `POST /ask`.

Point ingest at your own folder:

```powershell
python -m mmrag.cli ingest D:\docs\pdfs
```

## Sample corpus

`seed` writes five short PDFs we own:

- `northline_annual_2024.pdf` — revenue, regions, a table
- `dispatch_handbook.pdf` — retry rule, cash close, a figure
- `northline_finance_notes.pdf` — margin, cash, depot upgrade
- `northline_ops_review.pdf` — Q4 volume, fleet, a table
- `depot_safety_brief.pdf` — depot rules and incidents

Gold questions live in [`eval/gold.jsonl`](eval/gold.jsonl), including two out-of-corpus questions that should refuse.

## Eval

Retrieval and answers are separate. Numbers below are from the last local `mmrag eval` on the sample corpus, BM25 lane only (`MMRAG_USE_DENSE=0`, rerank off, CLIP off).

| Check | Result |
|---|---|
| Gold questions | 15 |
| Sample docs / chunks | 5 PDFs, 14 chunks (11 text, 2 table, 1 image) |
| Recall@5 | 1.000 |
| MRR | 1.000 |
| nDCG@5 | 1.000 |
| Answer contains gold fact | 1.000 |
| Citation precision | 0.628 |
| Refusal on out-of-corpus | 1.000 |

Do not treat BLEU from the old notebook as a product metric. That run scored 0.000 to 0.112.

## Layout

```
src/mmrag/ingest     PDF parse + chunking
src/mmrag/retrieve   BM25, dense, CLIP, RRF, rerank
src/mmrag/generate   citations + extractive / optional LLM answer
src/mmrag/eval       Recall@k, MRR, nDCG, gold runner
eval/gold.jsonl      workload questions
notebooks/           original assignment notebook
```

## Limits

- Sample PDFs are small on purpose. The eval numbers above are for that owned corpus, not a public leaderboard. Point ingest at a real folder for a larger corpus.
- CLIP and the cross-encoder download on first use. Set `MMRAG_USE_CLIP=0` or `MMRAG_USE_RERANK=0` to skip them.
- OCR needs Tesseract on the machine. Without it, figures are still indexed by caption and CLIP.
- Hash embeddings are a fallback when MiniLM is not installed. BM25 still runs.

## License

MIT. Original assignment notebook retained for history.
