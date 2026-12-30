"""TraceFold Core Engine — Deterministic Pairwise Code Provenance Analysis."""

from .canonicalizer import CanonicalizerV1, canonicalize_python, strip_docstrings_and_annotations
from .dfg_wl import IntraDFGExtractor, extract_dfg, wl_cosine_similarity, wl_feature_vector
from .token_baseline import normalized_tokens, tok3_jaccard
from .reference_corpus import DEMO_PRESETS, REFERENCE_ALGORITHMS, max_reference_similarity
from .evaluator import (
    CALIBRATED_THRESHOLDS,
    classify_evidence_band,
    evaluate_pair,
    extract_functions_from_source,
    scan_function_collections,
)
from .ollama_client import check_ollama_health, launder_code_with_ollama

__all__ = [
    "CALIBRATED_THRESHOLDS",
    "CanonicalizerV1",
    "DEMO_PRESETS",
    "IntraDFGExtractor",
    "REFERENCE_ALGORITHMS",
    "canonicalize_python",
    "check_ollama_health",
    "classify_evidence_band",
    "evaluate_pair",
    "extract_dfg",
    "extract_functions_from_source",
    "launder_code_with_ollama",
    "max_reference_similarity",
    "normalized_tokens",
    "scan_function_collections",
    "strip_docstrings_and_annotations",
    "tok3_jaccard",
    "wl_cosine_similarity",
    "wl_feature_vector",
]
