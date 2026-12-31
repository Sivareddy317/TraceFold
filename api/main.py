"""FastAPI REST Endpoints for TraceFold."""

from __future__ import annotations

import ast
import textwrap
import urllib.error
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tracefold_core import (
    CALIBRATED_THRESHOLDS,
    canonicalize_python,
    check_ollama_health,
    evaluate_pair,
    launder_code_with_ollama,
    scan_function_collections,
)
from .schemas import (
    BatchScanRequest,
    BatchScanResponse,
    CanonicalizeRequest,
    CanonicalizeResponse,
    LaunderRequest,
    LaunderResponse,
    PairAnalysisRequest,
    PairAnalysisResponse,
)

app = FastAPI(
    title="TraceFold Provenance API",
    description=(
        "Deterministic CPU-only API for pairwise Python function provenance analysis "
        "(5-Rule AST Canonicalization + Intra-Procedural DFG-WL + Normalized Token 3-Grams)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    ollama_ok, models = check_ollama_health()
    return {
        "status": "ok",
        "service": "tracefold-api",
        "thresholds": CALIBRATED_THRESHOLDS,
        "ollama_reachable": ollama_ok,
        "ollama_models": models,
    }


@app.post("/canonicalize", response_model=CanonicalizeResponse)
def canonicalize_endpoint(req: CanonicalizeRequest) -> CanonicalizeResponse:
    try:
        canon = canonicalize_python(req.code, apply_v1=req.apply_v1)
        return CanonicalizeResponse(canonical_code=canon)
    except SyntaxError as exc:
        raise HTTPException(status_code=422, detail=f"Python syntax error: {exc}") from exc


@app.post("/analyze/pair", response_model=PairAnalysisResponse)
def analyze_pair_endpoint(req: PairAnalysisRequest) -> PairAnalysisResponse:
    try:
        res = evaluate_pair(
            req.source_code,
            req.suspect_code,
            include_graph_details=req.include_graph_details,
        )
        return PairAnalysisResponse(**res)
    except SyntaxError as exc:
        raise HTTPException(status_code=422, detail=f"Python syntax error: {exc}") from exc


@app.post("/analyze/batch", response_model=BatchScanResponse)
def analyze_batch_endpoint(req: BatchScanRequest) -> BatchScanResponse:
    try:
        ref_pairs = [(item.filename, item.content) for item in req.reference_files]
        rows = scan_function_collections(
            reference_files=ref_pairs,
            suspect_filename=req.suspect_file.filename,
            suspect_source=req.suspect_file.content,
        )
        return BatchScanResponse(total_pairs=len(rows), results=rows)
    except SyntaxError as exc:
        raise HTTPException(status_code=422, detail=f"Python syntax error: {exc}") from exc


@app.post("/launder", response_model=LaunderResponse)
def launder_endpoint(req: LaunderRequest) -> LaunderResponse:
    try:
        ast.parse(textwrap.dedent(req.source_code))
        rewritten = launder_code_with_ollama(
            req.source_code,
            mode=req.mode,
            model=req.model,
            base_url=req.base_url,
        )
        analysis = evaluate_pair(req.source_code, rewritten)
        return LaunderResponse(
            rewritten_code=rewritten,
            analysis=PairAnalysisResponse(**analysis),
        )
    except urllib.error.URLError as exc:
        raise HTTPException(
            status_code=503,
            detail="Ollama server is unreachable. Start Ollama (`ollama serve`) or configure OLLAMA_BASE_URL.",
        ) from exc
    except SyntaxError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid Python syntax: {exc}") from exc


# Serve the recruiter-facing web UI and API from one Vercel project.
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
app.mount('/', StaticFiles(directory=WEB_DIR, html=True), name='frontend')
