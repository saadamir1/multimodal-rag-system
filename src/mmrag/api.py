from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from mmrag.config import Settings
from mmrag.pipeline import RAGPipeline

settings = Settings.from_env()
pipeline = RAGPipeline(settings)
app = FastAPI(title="Multimodal RAG", version="2.2.0")
WEB_DIR = Path(__file__).resolve().parent / "web"


class AskBody(BaseModel):
    query: str = Field(min_length=2)


class IngestBody(BaseModel):
    folder: str | None = None


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    chunks = pipeline.store.load_chunks()
    return {"ok": True, "chunks": len(chunks), "index_dir": str(settings.index_dir)}


@app.post("/ingest")
def ingest(body: IngestBody) -> dict:
    folder = Path(body.folder) if body.folder else settings.public_dir
    if not folder.exists() or not list(folder.glob("*.pdf")):
        pipeline.seed_sample()
        folder = settings.public_dir
    try:
        return pipeline.ingest_dir(folder)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ask")
def ask(body: AskBody) -> dict:
    if not pipeline.chunks:
        pipeline.load()
    if not pipeline.chunks:
        raise HTTPException(status_code=409, detail="Index is empty. Call /ingest first.")
    return pipeline.ask(body.query).to_dict()
