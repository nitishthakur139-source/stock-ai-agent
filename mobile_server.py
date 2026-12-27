"""
mobile_server.py
----------------
FastAPI backend serving the StockAI Progressive Web App (PWA) and REST API
for mobile browsers and Capacitor Android WebViews.

Run locally / over LAN:
    uvicorn mobile_server:app --host 0.0.0.0 --port 8000
or:
    python mobile_server.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ingest_books import (
    DEFAULT_BOOKS_DIR,
    DEFAULT_DB_DIR,
    ingest_pdf_file,
    list_indexed_sources,
)
from stock_agent import (
    DEFAULT_MEMORY_DB,
    analyze_stock,
    get_memory_logs,
    search_stocks,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="StockAI Research API",
    description="Mobile/PWA backend for deterministic + multi-persona AI stock research.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1, description="US or Indian (.NS / .BO) ticker symbol.")
    horizon: str = Field(default="3-6 months (Position)", description="Investment horizon.")
    api_key: str | None = Field(
        default=None,
        description="Optional Gemini API key (falls back to server GEMINI_API_KEY env var).",
    )


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(path=str(index_path), media_type="text/html")


@app.get("/manifest.json", include_in_schema=False)
def serve_manifest():
    manifest_path = STATIC_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="static/manifest.json not found.")
    return FileResponse(path=str(manifest_path), media_type="application/manifest+json")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {"status": "ok", "service": "StockAI Research API"}


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1, description="Company name or ticker to search."),
    limit: int = Query(default=8, ge=1, le=20),
) -> dict[str, Any]:
    try:
        results = search_stocks(query=q, max_results=limit)
        return {"query": q, "count": len(results), "results": results}
    except Exception as exc:
        logger.exception("Stock search error for %s", q)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/analyze")
def api_analyze(payload: AnalyzeRequest) -> dict[str, Any]:
    try:
        result = analyze_stock(
            ticker=payload.ticker,
            horizon=payload.horizon,
            api_key=payload.api_key,
            books_db_dir=DEFAULT_DB_DIR,
            memory_db_path=DEFAULT_MEMORY_DB,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Analysis error for %s", payload.ticker)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "memory_id": result.get("memory_id"),
        "recommendation": result["recommendation"],
        "metrics": result["metrics"],
        "news": result["news"],
        "chart": result["chart"],
        "book_rules": result.get("book_rules", []),
        "memory_context": result.get("memory_context", []),
        "disclaimer": result.get("disclaimer", ""),
    }


@app.get("/api/memory")
def api_memory(
    ticker: str | None = Query(default=None, description="Optional ticker filter."),
    limit: int = Query(default=30, ge=1, le=200),
) -> dict[str, Any]:
    try:
        entries = get_memory_logs(
            limit=limit,
            ticker=ticker,
            db_path=DEFAULT_MEMORY_DB,
        )
        return {"count": len(entries), "entries": entries}
    except Exception as exc:
        logger.exception("Failed to read memory logs")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/books")
def api_list_books() -> dict[str, Any]:
    try:
        sources = list_indexed_sources(db_dir=DEFAULT_DB_DIR)
        return {"count": len(sources), "sources": sources}
    except Exception as exc:
        logger.exception("Failed to list ChromaDB sources")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/books/upload")
async def api_upload_books(
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    uploads: list[UploadFile] = []
    if files:
        uploads.extend(files)
    if file:
        uploads.append(file)
    if not uploads:
        raise HTTPException(status_code=400, detail="No PDF file(s) provided.")

    DEFAULT_BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for uf in uploads:
        filename = Path(uf.filename or "upload.pdf").name
        if not filename.lower().endswith(".pdf"):
            results.append(
                {
                    "file": filename,
                    "status": "error",
                    "chunks_added": 0,
                    "message": "Only .pdf files are supported.",
                }
            )
            continue

        dest = DEFAULT_BOOKS_DIR / filename
        try:
            content = await uf.read()
            dest.write_bytes(content)
            report = ingest_pdf_file(pdf_path=dest, db_dir=DEFAULT_DB_DIR)
            results.append(report)
        except Exception as exc:
            logger.exception("Failed to ingest uploaded PDF %s", filename)
            results.append(
                {
                    "file": filename,
                    "status": "error",
                    "chunks_added": 0,
                    "message": str(exc),
                }
            )

    return {
        "results": results,
        "sources": list_indexed_sources(db_dir=DEFAULT_DB_DIR),
    }


if __name__ == "__main__":
    uvicorn.run("mobile_server:app", host="0.0.0.0", port=8000, reload=False)
