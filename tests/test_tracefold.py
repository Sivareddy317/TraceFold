"""Automated Test Suite for TraceFold Core & FastAPI Endpoints (pytest + unittest compatible)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tracefold_core import (  # noqa: E402
    DEMO_PRESETS,
    REFERENCE_ALGORITHMS,
    canonicalize_python,
    evaluate_pair,
    scan_function_collections,
)


class TestTraceFold(unittest.TestCase):
    def test_five_canonicalization_rules(self) -> None:
        # R1 (range-for -> while), R2 (+= -> = +), R3 (> -> <), R4 (x != 0 -> x), R5 (early-return else flatten)
        src = """
def sample(arr, limit):
    total = 0
    for i in range(len(arr)):
        if arr[i] != 0:
            if limit > arr[i]:
                return True
            else:
                total += arr[i]
    return False
"""
        canon = canonicalize_python(src, apply_v1=True)
        self.assertIn("while i < len(arr):", canon)
        self.assertIn("total = total + arr[i]", canon)
        self.assertIn("arr[i] < limit", canon)
        self.assertIn("if arr[i]:", canon)
        self.assertNotIn("else:", canon)

    def test_all_three_viva_presets(self) -> None:
        p1 = DEMO_PRESETS["1. Shallow Laundering Copy (Expected: High-Confidence Derivation)"]
        r1 = evaluate_pair(p1["src"], p1["sus"])
        self.assertEqual(r1["verdict"], "HIGH-CONFIDENCE DERIVATION")
        self.assertGreater(r1["tok3n_canon"], 0.80)
        self.assertGreater(r1["dfg_canon_h1"], 0.95)

        p2 = DEMO_PRESETS["2. Algorithmic Hard Negative: Primality Test (Expected: Convergence Ambiguity Band)"]
        r2 = evaluate_pair(p2["src"], p2["sus"])
        self.assertEqual(r2["verdict"], "CONVERGENCE AMBIGUITY BAND (MANUAL REVIEW)")

        p3 = DEMO_PRESETS["3. Deep Algorithmic Substitution (Expected: Low Provenance Overlap)"]
        r3 = evaluate_pair(p3["src"], p3["sus"])
        self.assertEqual(r3["verdict"], "LOW PROVENANCE OVERLAP (INDEPENDENT OR DEEP REWRITE)")

    def test_reference_corpus_completeness(self) -> None:
        self.assertEqual(len(REFERENCE_ALGORITHMS), 21)

    def test_batch_sample_scan(self) -> None:
        ref_txt = (PROJECT_ROOT / "samples" / "reference.py").read_text(encoding="utf-8")
        sus_txt = (PROJECT_ROOT / "samples" / "suspect.py").read_text(encoding="utf-8")
        rows = scan_function_collections([("reference.py", ref_txt)], "suspect.py", sus_txt)
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[0]["Evidence Band"], "HIGH-CONFIDENCE DERIVATION")

    def test_fastapi_endpoints_if_installed(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from api.main import app
        except ImportError:
            self.skipTest("fastapi not installed in current environment")

        client = TestClient(app)
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        p1 = DEMO_PRESETS["1. Shallow Laundering Copy (Expected: High-Confidence Derivation)"]
        pair_resp = client.post(
            "/analyze/pair",
            json={"source_code": p1["src"], "suspect_code": p1["sus"], "include_graph_details": True},
        )
        self.assertEqual(pair_resp.status_code, 200)
        body = pair_resp.json()
        self.assertEqual(body["verdict"], "HIGH-CONFIDENCE DERIVATION")
        self.assertEqual(len(body["src_dfg_nodes"]), 31)


if __name__ == "__main__":
    unittest.main(verbosity=2)
