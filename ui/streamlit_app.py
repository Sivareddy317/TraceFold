"""TraceFold Interactive Web Frontend (Streamlit)."""

from __future__ import annotations

import ast
import os
import sys
import textwrap
import urllib.error
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from tracefold_core import (  # noqa: E402
    CALIBRATED_THRESHOLDS,
    DEMO_PRESETS,
    check_ollama_health,
    evaluate_pair,
    extract_functions_from_source,
    launder_code_with_ollama,
    scan_function_collections,
)

API_URL = os.getenv("TRACEFOLD_API_URL", "").strip().rstrip("/")
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b").strip()


def run_pair_analysis(src_code: str, sus_code: str) -> dict:
    """Route to FastAPI backend if TRACEFOLD_API_URL is configured; otherwise run in-process."""
    if API_URL:
        resp = requests.post(
            f"{API_URL}/analyze/pair",
            json={"source_code": src_code, "suspect_code": sus_code, "include_graph_details": True},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    return evaluate_pair(src_code, sus_code, include_graph_details=True)


st.set_page_config(page_title="TraceFold — Code Provenance Inspector", layout="wide")

st.title("TraceFold: Function-Level LLM Code Laundering & Provenance Inspector")
st.caption(
    "Deterministic CPU-Only Pipeline: 5-Rule AST Canonicalization · Intra-Procedural DFG + Direction-Aware WL Kernel · "
    "Normalized Token 3-Grams · Calibrated Evidence Bands"
)

with st.sidebar:
    st.header("Calibrated Thresholds (Gemini Dev)")
    st.markdown(
        f"""
        - **`tok3n_canon` (v1):** `τ = {CALIBRATED_THRESHOLDS['tok3n_canon']:.2f}` *(Best Gemini ROC: 0.922)*
        - **`dfg_wl_canon` (`h=1`):** `τ = {CALIBRATED_THRESHOLDS['dfg_canon_h1']:.2f}` *(Ablation ROC: 0.864)*
        - **`dfg_wl_canon` (`h=3`):** `τ = {CALIBRATED_THRESHOLDS['dfg_canon_h3']:.2f}` *(Qwen F1: 0.762)*
        """
    )
    st.divider()
    mode_label = f"REST API ({API_URL})" if API_URL else "In-Process Engine (Cloud-Ready)"
    st.caption(f"**Execution Mode:** `{mode_label}`")
    st.info(
        "**Scope Boundary:** TraceFold checks *pairwise function provenance* (Source vs. Suspect). "
        "It is not a single-file AI-authorship classifier."
    )
    now_12h = datetime.now().strftime("%I:%M %p, %d %b %Y")
    st.caption(f"Local Session: {now_12h}")

tab1, tab2, tab3 = st.tabs(
    [
        "1. Pairwise Function Inspector",
        "2. Live Local LLM Laundering Test (Ollama)",
        "3. Multi-Function .py File Scanner",
    ]
)

# === TAB 1 ===
with tab1:
    preset_choice = st.selectbox(
        "One-Click Viva Demo Preset (All 3 Empirical Evidence Bands)",
        options=list(DEMO_PRESETS.keys()),
        index=0,
        key="viva_preset_select",
    )
    preset_data = DEMO_PRESETS[preset_choice]
    st.caption(f"**Scenario Note:** {preset_data['description']}")

    up_col1, up_col2 = st.columns(2)
    with up_col1:
        src_file = st.file_uploader("Optional: Upload Source .py file (overrides preset)", type=["py"], key="src_up")
        src_input = preset_data["src"]
        if src_file is not None:
            raw_src_txt = src_file.read().decode("utf-8", errors="replace")
            try:
                fn_map = extract_functions_from_source(raw_src_txt)
                if fn_map:
                    chosen = st.selectbox("Select Source Function", list(fn_map.keys()), key="src_fn_sel")
                    src_input = fn_map[chosen]
                else:
                    src_input = raw_src_txt
            except SyntaxError as exc:
                st.error(f"Syntax error in uploaded source file: {exc}")

    with up_col2:
        sus_file = st.file_uploader("Optional: Upload Suspect .py file (overrides preset)", type=["py"], key="sus_up")
        sus_input = preset_data["sus"]
        if sus_file is not None:
            raw_sus_txt = sus_file.read().decode("utf-8", errors="replace")
            try:
                fn_map = extract_functions_from_source(raw_sus_txt)
                if fn_map:
                    chosen = st.selectbox("Select Suspect Function", list(fn_map.keys()), key="sus_fn_sel")
                    sus_input = fn_map[chosen]
                else:
                    sus_input = raw_sus_txt
            except SyntaxError as exc:
                st.error(f"Syntax error in uploaded suspect file: {exc}")

    c1, c2 = st.columns(2)
    with c1:
        src_code = st.text_area(
            "Source / Reference Function (f_s)",
            value=src_input,
            height=225,
            key=f"src_area_{preset_choice}",
        )
    with c2:
        sus_code = st.text_area(
            "Suspect Candidate Function (f_c)",
            value=sus_input,
            height=225,
            key=f"sus_area_{preset_choice}",
        )

    if st.button("Analyze Provenance", type="primary"):
        try:
            res = run_pair_analysis(src_code, sus_code)
            getattr(st, res["alert_level"])(f"**{res['verdict']}** — {res['explanation']}")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "tok3n_canon (v1)",
                f"{res['tok3n_canon']:.3f}",
                delta=f"{res['tok3n_canon'] - res['tok3_raw']:+.3f} vs raw",
            )
            m2.metric(
                "DFG-WL h=1 (v1)",
                f"{res['dfg_canon_h1']:.3f}",
                delta="Best DFG depth",
            )
            m3.metric(
                "DFG-WL h=3 (v1)",
                f"{res['dfg_canon_h3']:.3f}",
                delta=f"{res['dfg_canon_h3'] - res['dfg_raw_h3']:+.3f} vs raw",
            )
            m4.metric("Raw tok3_norm", f"{res['tok3_raw']:.3f}")
            m5.metric("Raw DFG-WL h=3", f"{res['dfg_raw_h3']:.3f}")

            st.caption(
                f"Advisory 21-Algorithm Reference Check: Closest textbook template = "
                f"`{res['advisory_reference_algo']}` "
                f"(similarity = `{res['advisory_reference_sim']:.3f}`; informational only—not used as an exclusion gate)."
            )

            st.subheader("5-Rule AST Canonicalized Representation (What Detectors Actually Compare)")
            cc1, cc2 = st.columns(2)
            with cc1:
                st.code(res["src_v1"], language="python")
            with cc2:
                st.code(res["sus_v1"], language="python")

            with st.expander("Inspect Extracted Intra-Procedural Data-Flow Graph (DFG) Nodes & Edges"):
                src_nodes = res.get("src_dfg_nodes") or []
                sus_nodes = res.get("sus_dfg_nodes") or []
                g1, g2 = st.columns(2)
                with g1:
                    st.write(f"**Source DFG:** {len(src_nodes)} nodes, {res.get('src_dfg_edge_count', 0)} edges")
                    st.dataframe(pd.DataFrame(src_nodes), use_container_width=True, height=200)
                with g2:
                    st.write(f"**Suspect DFG:** {len(sus_nodes)} nodes, {res.get('sus_dfg_edge_count', 0)} edges")
                    st.dataframe(pd.DataFrame(sus_nodes), use_container_width=True, height=200)
        except SyntaxError as exc:
            st.error(f"Python syntax error: {exc}")
        except requests.RequestException as exc:
            st.error(f"Backend API request failed: {exc}")

# === TAB 2 ===
with tab2:
    st.subheader("Live Adversarial Laundering Stress-Test via Ollama")
    st.write(
        "Generates an on-the-fly LLM rewrite using an Ollama server (`OLLAMA_BASE_URL`), "
        "verifies valid Python syntax, and measures raw vs. canonicalized detection recovery."
    )
    cfg1, cfg2 = st.columns(2)
    with cfg1:
        ollama_url = st.text_input("Ollama Server URL", value=DEFAULT_OLLAMA_URL)
    with cfg2:
        ollama_model = st.text_input("Ollama Model Name", value=DEFAULT_OLLAMA_MODEL)

    reachable, installed = check_ollama_health(ollama_url)
    if reachable:
        st.success(f"Connected to Ollama at `{ollama_url}` (Available models: {', '.join(installed) or 'none listed'})")
    else:
        st.warning(
            f"Ollama is not reachable at `{ollama_url}`. For local runs, start `ollama serve`. "
            "On public cloud hosting without a GPU tunnel, use Tab 1 and Tab 3 (100% CPU-only)."
        )

    launder_mode = st.radio(
        "Laundering Attack Level",
        options=["shallow", "deep"],
        format_func=lambda m: (
            "Shallow Rewrite (rename + loop/branch idioms, same algorithm)"
            if m == "shallow"
            else "Deep Rewrite (algorithm / data-structure substitution)"
        ),
        horizontal=True,
    )
    live_preset = st.selectbox(
        "Starter Function for Live Laundering",
        options=["has_close_elements (Nested Loops)", "is_prime (Trial Division)"],
        key="live_starter_select",
    )
    live_default = (
        DEMO_PRESETS["1. Shallow Laundering Copy (Expected: High-Confidence Derivation)"]["src"]
        if "has_close_elements" in live_preset
        else DEMO_PRESETS["2. Algorithmic Hard Negative: Primality Test (Expected: Convergence Ambiguity Band)"]["src"]
    )
    live_src = st.text_area(
        "Original Function to Launder",
        value=live_default,
        height=190,
        key=f"live_src_{live_preset}",
    )

    if st.button("Run Live LLM Laundering Attack", type="primary"):
        try:
            ast.parse(textwrap.dedent(live_src))
            with st.spinner(f"Running {launder_mode} laundering via {ollama_model}..."):
                rewritten = launder_code_with_ollama(
                    live_src,
                    mode=launder_mode,
                    model=ollama_model,
                    base_url=ollama_url,
                )
            res = run_pair_analysis(live_src, rewritten)
            getattr(st, res["alert_level"])(f"**{res['verdict']}** — {res['explanation']}")

            c_orig, c_rew = st.columns(2)
            with c_orig:
                st.markdown("**Original Source**")
                st.code(live_src, language="python")
            with c_rew:
                st.markdown(f"**{ollama_model} ({launder_mode.title()} Rewrite)**")
                st.code(rewritten, language="python")

            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "tok3_raw": res["tok3_raw"],
                            "tok3n_canon (tau=0.34)": res["tok3n_canon"],
                            "dfg_raw_h3": res["dfg_raw_h3"],
                            "dfg_canon_h1 (tau=0.72)": res["dfg_canon_h1"],
                            "dfg_canon_h3 (tau=0.53)": res["dfg_canon_h3"],
                            "Exact Canon DFG Collapse": res["exact_canon_dfg"],
                        }
                    ]
                ),
                use_container_width=True,
            )
        except urllib.error.URLError:
            st.error(f"Could not reach Ollama at {ollama_url}. Start Ollama first (`ollama serve`).")
        except SyntaxError as exc:
            st.error(f"Generated output failed AST syntax check: {exc}")

# === TAB 3 ===
with tab3:
    st.subheader("Batch Multi-Function .py File Scanner")
    st.write(
        "Upload one or more **Reference `.py` files** and one **Suspect `.py` file**. "
        "TraceFold extracts all top-level functions and ranks every Source-Suspect pair."
    )
    ref_files = st.file_uploader("Upload Reference .py File(s)", type=["py"], accept_multiple_files=True)
    target_file = st.file_uploader("Upload Suspect .py File", type=["py"], key="batch_target")

    if ref_files and target_file and st.button("Scan All Function Pairs", type="primary"):
        valid_refs: list[tuple[str, str]] = []
        for rf in ref_files:
            txt = rf.read().decode("utf-8", errors="replace")
            try:
                ast.parse(txt)
                valid_refs.append((rf.name, txt))
            except SyntaxError:
                st.warning(f"Skipped `{rf.name}` due to syntax error.")

        try:
            sus_txt = target_file.read().decode("utf-8", errors="replace")
            rows = scan_function_collections(valid_refs, target_file.name, sus_txt)
            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True)
                st.download_button(
                    "Download Audit Report (CSV)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="tracefold_provenance_audit.csv",
                    mime="text/csv",
                )
            else:
                st.warning("No top-level Python functions (`def ...`) found in the uploaded files.")
        except SyntaxError as exc:
            st.error(f"Suspect file syntax error: {exc}")
