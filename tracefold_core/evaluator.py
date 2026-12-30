"""Pairwise Provenance Evaluator, Evidence-Band Classifier, and Batch File Scanner."""

from __future__ import annotations

import ast
from typing import Any

from .canonicalizer import canonicalize_python
from .dfg_wl import extract_dfg, wl_cosine_similarity
from .reference_corpus import max_reference_similarity
from .token_baseline import tok3_jaccard

CALIBRATED_THRESHOLDS = {
    "tok3n_canon": 0.34,
    "dfg_canon_h1": 0.72,
    "dfg_canon_h3": 0.53,
    "high_conf_tok3n": 0.70,
    "high_conf_dfg_h1": 0.85,
}


def extract_functions_from_source(source_text: str) -> dict[str, str]:
    """Extract all top-level `def` functions from a Python module."""
    tree = ast.parse(source_text)
    funcs: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = ast.unparse(node)
    return funcs


def classify_evidence_band(scores: dict[str, Any]) -> tuple[str, str, str]:
    """Assign one of three calibrated provenance bands instead of a brittle binary label."""
    tok = float(scores["tok3n_canon"])
    dfg1 = float(scores["dfg_canon_h1"])
    dfg3 = float(scores["dfg_canon_h3"])

    if scores.get("exact_canon_dfg") or (
        tok >= CALIBRATED_THRESHOLDS["high_conf_tok3n"]
        and dfg1 >= CALIBRATED_THRESHOLDS["high_conf_dfg_h1"]
    ):
        return (
            "HIGH-CONFIDENCE DERIVATION",
            "error",
            "Exceeds both calibrated thresholds and sits well above the 33%–57% hard-negative "
            "convergence ceiling (typical of shallow variable/idiom laundering).",
        )
    if (
        tok >= CALIBRATED_THRESHOLDS["tok3n_canon"]
        or dfg3 >= CALIBRATED_THRESHOLDS["dfg_canon_h3"]
        or dfg1 >= CALIBRATED_THRESHOLDS["dfg_canon_h1"]
    ):
        return (
            "CONVERGENCE AMBIGUITY BAND (MANUAL REVIEW)",
            "warning",
            "Crosses dev-calibrated threshold (tok3n_canon >= 0.34 or dfg_wl_canon >= 0.53), "
            "but falls inside the empirical 33%–57% hard-negative zone where independent "
            "same-task implementations naturally collide.",
        )
    return (
        "LOW PROVENANCE OVERLAP (INDEPENDENT OR DEEP REWRITE)",
        "success",
        "Below calibrated thresholds. Either independently authored or transformed via deep "
        "algorithmic/data-structure substitution (which evades static function-level similarity).",
    )


def evaluate_pair(src_code: str, sus_code: str, include_graph_details: bool = False) -> dict[str, Any]:
    """Compute raw and 5-rule canonicalized similarity metrics and Evidence-Band verdict."""
    src_clean = canonicalize_python(src_code, apply_v1=False)
    sus_clean = canonicalize_python(sus_code, apply_v1=False)
    src_v1 = canonicalize_python(src_code, apply_v1=True)
    sus_v1 = canonicalize_python(sus_code, apply_v1=True)

    dfg_h3 = wl_cosine_similarity(src_v1, sus_v1, h=3)
    dfg_h1 = wl_cosine_similarity(src_v1, sus_v1, h=1)
    tok_raw = tok3_jaccard(src_clean, sus_clean)
    tok_v1 = tok3_jaccard(src_v1, sus_v1)
    dfg_raw = wl_cosine_similarity(src_clean, sus_clean, h=3)
    ref_name, ref_sim = max_reference_similarity(sus_v1)

    result: dict[str, Any] = {
        "src_v1": src_v1,
        "sus_v1": sus_v1,
        "tok3_raw": tok_raw,
        "tok3n_canon": tok_v1,
        "dfg_raw_h3": dfg_raw,
        "dfg_canon_h1": dfg_h1,
        "dfg_canon_h3": dfg_h3,
        "exact_canon_dfg": dfg_h3 == 1.0,
        "advisory_reference_algo": ref_name,
        "advisory_reference_sim": ref_sim,
    }
    verdict, level, explanation = classify_evidence_band(result)
    result["verdict"] = verdict
    result["alert_level"] = level
    result["explanation"] = explanation

    if include_graph_details:
        dfg_s = extract_dfg(src_v1)
        dfg_c = extract_dfg(sus_v1)
        result["src_dfg_nodes"] = [{"id": k, "label": v} for k, v in dfg_s.nodes.items()]
        result["sus_dfg_nodes"] = [{"id": k, "label": v} for k, v in dfg_c.nodes.items()]
        result["src_dfg_edge_count"] = len(dfg_s.edges)
        result["sus_dfg_edge_count"] = len(dfg_c.edges)

    return result


def scan_function_collections(
    reference_files: list[tuple[str, str]],
    suspect_filename: str,
    suspect_source: str,
) -> list[dict[str, Any]]:
    """Compare all top-level functions in a suspect module against a list of reference modules."""
    ref_entries: list[tuple[str, str, str]] = []
    for fname, content in reference_files:
        for fn_name, fn_code in extract_functions_from_source(content).items():
            ref_entries.append((fname, fn_name, fn_code))

    sus_entries = list(extract_functions_from_source(suspect_source).items())
    rows: list[dict[str, Any]] = []
    for sus_fn, sus_code in sus_entries:
        for ref_fname, ref_fn, ref_code in ref_entries:
            res = evaluate_pair(ref_code, sus_code)
            rows.append(
                {
                    "Suspect File": suspect_filename,
                    "Suspect Function": sus_fn,
                    "Reference File": ref_fname,
                    "Reference Function": ref_fn,
                    "tok3n_canon": res["tok3n_canon"],
                    "dfg_canon_h1": res["dfg_canon_h1"],
                    "dfg_canon_h3": res["dfg_canon_h3"],
                    "Exact Canon DFG": res["exact_canon_dfg"],
                    "Evidence Band": res["verdict"],
                }
            )
    rows.sort(key=lambda r: (r["tok3n_canon"], r["dfg_canon_h1"]), reverse=True)
    return rows
