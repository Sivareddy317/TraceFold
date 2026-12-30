"""Pydantic v2 Request and Response Schemas for the TraceFold REST API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class CanonicalizeRequest(BaseModel):
    code: str = Field(..., min_length=1, description="Python function or module source code.")
    apply_v1: bool = Field(True, description="Apply all 5 AST canonicalization rules (R1-R5).")


class CanonicalizeResponse(BaseModel):
    canonical_code: str


class PairAnalysisRequest(BaseModel):
    source_code: str = Field(..., min_length=1, description="Reference/source Python function.")
    suspect_code: str = Field(..., min_length=1, description="Suspect candidate Python function.")
    include_graph_details: bool = Field(False, description="Include extracted DFG node lists.")


class PairAnalysisResponse(BaseModel):
    src_v1: str
    sus_v1: str
    tok3_raw: float
    tok3n_canon: float
    dfg_raw_h3: float
    dfg_canon_h1: float
    dfg_canon_h3: float
    exact_canon_dfg: bool
    advisory_reference_algo: str
    advisory_reference_sim: float
    verdict: str
    alert_level: str
    explanation: str
    src_dfg_nodes: list[dict] | None = None
    sus_dfg_nodes: list[dict] | None = None
    src_dfg_edge_count: int | None = None
    sus_dfg_edge_count: int | None = None


class SourceModuleItem(BaseModel):
    filename: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class BatchScanRequest(BaseModel):
    reference_files: list[SourceModuleItem] = Field(..., min_length=1)
    suspect_file: SourceModuleItem


class BatchScanResponse(BaseModel):
    total_pairs: int
    results: list[dict]


class LaunderRequest(BaseModel):
    source_code: str = Field(..., min_length=1)
    mode: Literal["shallow", "deep"] = "shallow"
    model: str | None = None
    base_url: str | None = None


class LaunderResponse(BaseModel):
    rewritten_code: str
    analysis: PairAnalysisResponse
