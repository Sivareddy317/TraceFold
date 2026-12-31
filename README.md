<div align="center">

<h1>TraceFold</h1>

<p>
  <strong>Deterministic Function-Level LLM Code Laundering &amp; Provenance Inspector</strong>
</p>

<p>
  <a href="#-get-started">Quickstart</a> &nbsp;|&nbsp;
  <a href="#-system-architecture">Architecture</a> &nbsp;|&nbsp;
  <a href="#-interactive-web-application-preview">Live UI Preview</a> &nbsp;|&nbsp;
  <a href="#-empirical-benchmark-highlights">Benchmarks</a> &nbsp;|&nbsp;
  <a href="#-rest-api-reference">REST API</a> &nbsp;|&nbsp;
  <a href="#-roadmap">Roadmap</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Compute-100%25%20CPU--Only-22C55E?style=flat-square" alt="CPU Only" />
  <img src="https://img.shields.io/badge/Benchmark-HumanEval%20%7C%20Gemini%20%26%20Qwen2.5-6366F1?style=flat-square" alt="Benchmark" />
</p>

</div>

---

## 📕 Table of Contents

- [💡 What is TraceFold?](#-what-is-tracefold)
- [🎮 Get Started](#-get-started)
- [🔥 Latest Updates](#-latest-updates)
- [🌟 Key Features](#-key-features)
- [🔎 System Architecture](#-system-architecture)
- [🖥️ Interactive Web Application Preview](#%EF%B8%8F-interactive-web-application-preview)
- [📊 Empirical Benchmark Highlights](#-empirical-benchmark-highlights)
- [📁 Repository Structure](#-repository-structure)
- [🏠 Local & Cloud Deployment](#-local--cloud-deployment)
- [🔌 REST API Reference](#-rest-api-reference)
- [📚 Documentation & Research Artifacts](#-documentation--research-artifacts)
- [📜 Roadmap](#-roadmap)
- [🙌 Contributing & Citation](#-contributing--citation)

---

## 💡 What is TraceFold?

**TraceFold** is a deterministic, CPU-only **pairwise function provenance engine, REST microservice, and interactive inspection workbench** built to detect and stress-test **LLM-assisted code laundering** (plagiarism disguised via identifier renaming, control-flow rewriting, comparison flipping, and statement restructuring).

Unlike single-file AI-authorship classifiers that attempt to guess whether an isolated file was written by an LLM, TraceFold solves **source-to-suspect provenance** $(f_s, f_c)$: given a reference implementation $f_s$ and a suspect candidate $f_c$, it normalizes superficial syntactic transformations via a **5-rule Python AST canonicalizer**, extracts **intra-procedural Data-Flow Graphs (DFGs)** scored with a **direction-aware Weisfeiler–Lehman (WL) graph kernel** alongside **identifier-normalized token 3-grams**, and routes every pair into **calibrated provenance evidence bands** rather than brittle binary labels.

> **Core Empirical Takeaway:** Across functionally verified HumanEval rewrites from both **Gemini** and local **Qwen2.5-Coder-7B**, TraceFold proves that while canonicalization recovers shallow/idiom laundering, independent same-task solutions hit a **generator-invariant 33%–57% hard-negative false-positive floor**—motivating calibrated three-zone triage over naive single-threshold accusations.

---

## 🎮 Get Started

- **Run Locally:** Install the Python requirements and launch the Streamlit workbench, FastAPI API, or static web demo. See [Local & Cloud Deployment](#-local--cloud-deployment).
- **Zero API Keys Required:** The Python canonicalizer, DFG-WL kernel, token baseline, batch scanner, and Viva presets run **offline on CPU**. The static browser fallback is only an approximate token-overlap demo; use FastAPI for the actual TraceFold metrics and evidence bands.

---

## 🔥 Latest Updates

- **2026-12-30 — v1.0.0 Structured Production & Research Release:** Separated the monolithic prototype into a modular `tracefold_core/` engine, `api/` FastAPI REST microservice, `ui/` Streamlit frontend, `experiments/` reproducible IEEE harness, and automated `tests/` suite.
- **2026-12-30 — Three-Band Evidence Classifier & One-Click Presets:** Added calibrated triage zones (*High-Confidence Derivation*, *Convergence Ambiguity Band*, and *Low Provenance Overlap*) plus one-click presets including the `is_prime` vs. $6k \pm 1$ wheel optimization hard-negative test case.
- **2026-12-29 — Cross-Generator Generalization Audit:** Evaluated dev-calibrated thresholds across local `qwen2.5-coder:7b` rewrites (`n = 93` verified outputs), uncovering a **78.8% vs. 3.0% canonical DFG collapse gap** between Qwen and Gemini.
- **2026-12-28 — Paired Bootstrap & Component Ablations:** Completed $B = 1,000$ paired bootstrap confidence intervals across leave-one-out AST rules, v2 rule candidates, WL depths ($h \in \{1, 2, 3, 4\}$), and control-dependence edge toggles.

---

## 🌟 Key Features

### 🧬 Deterministic 5-Rule AST Canonicalization (`R1`–`R5`)
- **Semantics-Preserving Normalization:** Strips docstrings and type annotations, lowers index-based `for ... range(...)` loops into canonical `while` loops (`R1`), expands augmented assignments (`+=` $	o$ `= +`, `R2`), normalizes comparison directions (`>`/`>=` $	o$ `<`/`<=`, `R3`), simplifies explicit zero truthiness (`x != 0` $	o$ `x`, `R4`), and flattens early-return `else`/`elif` blocks (`R5`).
- **Saturated Complexity:** Controlled ablations confirm the 5 core rules capture the available normalization gain without the recall regression introduced by aggressive v2 rules.

### 🕸️ Dual Lexical & Structural Provenance Scoring
- **Identifier-Normalized Token 3-Grams (`tok3n_canon`):** Replaces non-keyword identifiers with `ID`, numbers with `NUM`, and strings with `STR` after AST canonicalization, achieving **0.922 ROC-AUC** on Gemini test splits and **0.870 F1** on Qwen.
- **Intra-Procedural DFG + Direction-Aware WL Kernel (`dfg_wl_canon`):** Constructs a variable-erased graph over semantic operations (`PARAM`, `BINOP`, `COMPARE`, `CALL`, `METHOD`, `IF`, `WHILE`, `RETURN`) with separate data-flow and control-dependence edges, hashed via direction-aware Weisfeiler–Lehman subtree refinement ($h=1$ and $h=3$).

### 🎯 Calibrated Three-Zone Evidence Classifier
- Replaces fragile binary "Plagiarized / Clean" flags with three empirically grounded decision bands:
  1. **High-Confidence Derivation:** Exact canonical DFG collapse (`1.000`) or `tok3n_canon >= 0.70` and `dfg_canon_h1 >= 0.85` (above the hard-negative ceiling).
  2. **Convergence Ambiguity Band (Manual Review):** Crosses dev-calibrated thresholds (`tok3n_canon >= 0.34`, `dfg_canon_h3 >= 0.53`, or `dfg_canon_h1 >= 0.72`) inside the **33%–57% same-task collision zone**.
  3. **Low Provenance Overlap:** Below calibrated thresholds (independent authorship or deep algorithmic/data-structure substitution).

### ⚡ Live Local LLM Adversarial Stress-Test & Multi-File Scanner
- **Tab 2 (Ollama Attack Simulator):** Connects to local `ollama serve` (`qwen2.5-coder:7b`) to generate live *Shallow* or *Deep* rewrites, verifies syntax via `ast.parse()`, and compares raw vs. canonicalized detection recovery in real time.
- **Tab 3 (Batch `.py` Module Scanner):** Extracts all top-level functions across uploaded Reference and Suspect `.py` files, ranks every $(f_s, f_c)$ pair, and exports a downloadable CSV audit report.

---

## 🔎 System Architecture

<div align="center">
  <img src="assets/architecture.png" alt="TraceFold System Architecture" width="100%" />
</div>

### End-to-End Execution Flow
1. **Input Ingestion:** Accepts standalone Python functions (via UI or `/analyze/pair`) or multi-function `.py` modules (via Tab 3 or `/analyze/batch`).
2. **AST Canonicalization (`tracefold_core/canonicalizer.py`):** Parses source into a Python AST, strips non-semantic metadata, applies rules `R1`–`R5`, and unparses into normalized Python code.
3. **Dual Feature Extraction (`dfg_wl.py` & `token_baseline.py`):** Computes normalized token 3-gram Jaccard similarity alongside direction-aware WL subtree cosine similarity at depths $h=1$ and $h=3$.
4. **Evidence-Band Triage (`evaluator.py`):** Classifies the pair against Gemini-dev calibrated thresholds and attaches an informational similarity check against 21 canonical textbook algorithms (`reference_corpus.py`) without applying destructive exclusion filtering.

---

## 🖥️ Interactive Web Application Preview

### 1. Pairwise Function Inspector & 5-Rule Canonicalized Diff
Comparing `has_close_elements` (`for ... range(len(...))` + `<`) against a laundered `while`-loop rewrite with flipped comparisons (`limit > abs(...)`) and renamed identifiers: raw DFG similarity drops to **0.173**, while 5-rule canonicalization recovers `tok3n_canon = 0.812` (`+0.440`) and `DFG-WL h=1 = 0.967` (**High-Confidence Derivation**).

<div align="center">
  <img src="assets/ui_tab1_inspector.png" alt="TraceFold Pairwise Function Inspector" width="96%" />
</div>

### 2. Hard-Negative Triage (Convergence Ambiguity Band)
Comparing two genuinely independent primality tests—trial division (`is_prime`, 21 DFG nodes) vs. $6k \pm 1$ wheel optimization (`check_prime`, 45 DFG nodes)—isolates the pair inside the **Convergence Ambiguity Band** (`tok3n_canon = 0.518`, `DFG-WL h=3 = 0.594`) rather than issuing a false accusation.

<div align="center">
  <img src="assets/ui_tab1_hard_negative.png" alt="TraceFold Hard Negative Convergence Band" width="96%" />
</div>

### 3. Live Adversarial Laundering Stress-Test (Local Ollama)
Running `qwen2.5-coder:7b` live on `localhost:11434` demonstrates conservative identifier renaming under shallow laundering (`1.000` exact canonical collapse) vs. structural evasion under deep data-structure substitution.

<div align="center">
  <img src="assets/ui_tab2_ollama.png" alt="TraceFold Live Ollama Laundering Stress-Test" width="96%" />
</div>

---

## 📊 Empirical Benchmark Highlights

All benchmark figures below are verified directly from the frozen datasets in `data/` and checksummed outputs in `results/hashes.csv` (stratified HumanEval dev $n=35$ tasks, locked test $n=35$ tasks; all LLM rewrites verified via isolated subprocess unit tests).

<div align="center">
  <img src="assets/benchmark_results.png" alt="TraceFold Empirical Benchmark Results" width="96%" />
</div>

| Detector Family | Config / Depth | Dev $	au$ | Gemini Test ROC-AUC | Gemini Test F1 | Gemini Hard-Neg FPR | Qwen2.5-7B Test ROC-AUC | Qwen2.5-7B Test F1 | Qwen Hard-Neg FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Token 3-Gram (`tok3n_canon`)** | v1 (5 rules) | `0.34` | **0.922** | **0.562** | 45.7% | **0.927** | **0.870** | 56.7% |
| **Token 3-Gram (`tok3_norm`)** | Raw (no canon) | `0.34` | 0.874 | 0.449 | 34.3% | 0.903 | 0.831 | 53.3% |
| **DFG-WL (`dfg_canon_h1`)** | v1, depth $h=1$ | `0.72` | **0.864** | **0.518** | 42.9% | 0.889 | 0.750 | 33.3% |
| **DFG-WL (`dfg_wl_canon`)** | v1, depth $h=3$ | `0.53` | 0.826 | 0.481 | 40.0% | 0.884 | **0.762** | 33.3% |
| **DFG-WL (`dfg_wl`)** | Raw, depth $h=3$ | `0.53` | 0.757 | 0.351 | 31.4% | 0.837 | 0.721 | 33.3% |

---

## 📁 Repository Structure

```text
TraceFold/
├── app.py                          # Root Streamlit entrypoint (cloud deployment target)
├── requirements.txt                # Python runtime dependencies for local app/API
├── requirements-dev.txt            # Test-only dependencies (pytest + httpx)
├── pyproject.toml                  # Vercel FastAPI entrypoint
├── Dockerfile                      # Container build for Streamlit UI (:8501) or FastAPI (:8000)
├── .env.example                    # Safe environment variable template (zero secrets)
├── .gitignore                      # Excludes .env, __pycache__, .venv, IDE caches, CSV exports
├── README.md                       # Project documentation, benchmarks & deployment guide
├── assets/                         # High-DPI diagrams & UI screenshots rendered in README
│   ├── architecture.png
│   ├── benchmark_results.png
│   ├── ui_tab1_inspector.png
│   ├── ui_tab1_hard_negative.png
│   └── ui_tab2_ollama.png
├── tracefold_core/                 # Modular deterministic provenance library (zero UI imports)
│   ├── __init__.py
│   ├── canonicalizer.py            # 5-rule Python AST canonicalizer (R1–R5)
│   ├── dfg_wl.py                   # Intra-procedural DFG extractor & direction-aware WL kernel
│   ├── token_baseline.py           # Identifier-normalized token 3-gram Jaccard baseline
│   ├── reference_corpus.py         # 21-algorithm advisory template corpus & Viva Demo Presets
│   ├── evaluator.py                # Pairwise scoring, batch scanner & 3-band Evidence Classifier
│   └── ollama_client.py            # Health-checked Ollama client for local/tunneled tests
├── api/                            # FastAPI REST microservice
│   ├── __init__.py
│   ├── schemas.py                  # Pydantic v2 request/response schemas
│   └── main.py                     # REST endpoints (/health, /canonicalize, /analyze/*, /launder)
├── ui/                             # Streamlit interactive web application
│   └── streamlit_app.py            # 3-tab provenance inspector & CSV audit exporter
├── web/                            # Vanilla HTML/CSS/JS frontend served by FastAPI
│   ├── index.html
│   ├── styles.css
│   └── app.js                      # Browser UI and same-origin API client
├── experiments/                    # Reproducible IEEE benchmark & ablation scripts
│   ├── run_experiment.py           # CLI runner resolving ../data paths for frozen scripts
│   ├── llm_generate.py             # Multi-prompt LLM dataset generator
│   ├── llm_verify.py               # Isolated subprocess HumanEval functional verifier
│   ├── llm_score.py                # Pairwise similarity scoring across dataset splits
│   ├── calibration_harness.py      # Dev-set threshold calibration & paired bootstrap CI
│   ├── ablation_eval.py            # Leave-one-out, v2 add-one, WL depth & edge ablations
│   ├── cross_generator_eval.py     # Cross-LLM generalization (Gemini vs. Qwen2.5-Coder)
│   └── ...                         # dev_eval, final_test_eval, failure_analysis, size_analysis
├── data/                           # Verified benchmark splits & HumanEval task manifest
│   ├── HumanEval.jsonl.gz
│   ├── tasks.json
│   ├── llm_launder_dataset.jsonl
│   ├── llm_launder_dataset_indep2.jsonl
│   ├── llm_launder_dataset_qwen.jsonl
│   └── llm_verify_log.jsonl
├── results/                        # Frozen, SHA-256 checksummed evaluation artifacts
│   ├── ablation_dev.csv
│   ├── ablation_test.csv
│   ├── llm_scores.csv
│   ├── failure_report.md
│   └── hashes.csv
├── samples/                        # Ready-to-upload .py test modules for Tab 3 scanner
│   ├── reference.py
│   └── suspect.py
└── tests/                          # Automated unit & API integration tests
    └── test_tracefold.py
```

---

## 🏠 Local & Cloud Deployment

### 🐳 Docker Deployment

#### Prerequisites
- Docker $\ge$ 24.0.0 (CPU-only; runs comfortably on 1 vCPU and 1 GB RAM).

#### Start the Application Container
1. Clone the repository and build the container image:
   ```bash
   git clone https://github.com/Sivareddy317/TraceFold.git
   cd TraceFold
   docker build -t tracefold:latest .
   ```
2. Launch the **Streamlit Web UI** on port `8501`:
   ```bash
   docker run -d --name tracefold-ui -p 8501:8501 tracefold:latest
   ```
3. *(Optional)* Launch the **FastAPI REST Microservice** on port `8000`:
   ```bash
   docker run -d --name tracefold-api -p 8000:8000 tracefold:latest      uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```
4. Verify API health:
   ```bash
   curl -f http://127.0.0.1:8000/health
   ```

---

### 🔨 Launch from Source

#### Prerequisites
- Python **3.10+** (tested on Python 3.10 and 3.12).
- *(Optional, for Tab 2 live attacks)* [Ollama](https://ollama.com) with `ollama pull qwen2.5-coder:7b`.

#### Step-by-Step Setup
1. Clone the repository and create a virtual environment:
   ```bash
   git clone https://github.com/Sivareddy317/TraceFold.git
   cd TraceFold
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```
2. Install dependencies and copy the environment template:
   ```bash
   pip install -r requirements-dev.txt
   # Windows PowerShell:
   Copy-Item .env.example .env
   # Linux / macOS:
   cp .env.example .env
   ```
3. Run the automated verification test suite:
   ```bash
   python tests/test_tracefold.py
   ```
4. Start the **Streamlit Interactive Workbench**:
   ```bash
   streamlit run app.py --server.address 127.0.0.1
   ```
   Open `http://127.0.0.1:8501` in your browser.
5. *(Optional)* Start the **FastAPI REST Server** in a second terminal:
   ```bash
   uvicorn api.main:app --reload --port 8000
   ```
   Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.
6. *(Optional)* Run the plain HTML/CSS/JS frontend locally in a third terminal:
   ```bash
   python -m http.server 4173 --directory web
   ```
   Open `http://127.0.0.1:4173`. In the sidebar, enter `http://127.0.0.1:8000` and choose **Save & Ping** to use the real FastAPI analysis. Without FastAPI, the page stays usable in browser estimate mode; those estimates are not the calibrated TraceFold metrics.
7. *(Optional)* Reproduce the frozen IEEE benchmark and ablation tables:
   ```bash
   python experiments/run_experiment.py final_test_eval.py
   python experiments/run_experiment.py ablation_eval.py --final
   python experiments/run_experiment.py cross_generator_eval.py --other llm_launder_dataset_qwen.jsonl
   ```

---

### ☁️ Cloud Deployment

- **Vercel Full Application:** Import this GitHub repository, keep **Root Directory** at the repository root, and choose the **FastAPI** preset. `pyproject.toml` points Vercel to `api.main:app`; the FastAPI app serves the `web/` frontend and exact `/analyze/*` API routes from the same deployment. The browser automatically uses the same-origin API on `*.vercel.app`. Tab 2 still needs an Ollama server reachable by the hosted API.
- **FastAPI Backend:** Run `uvicorn api.main:app --host 0.0.0.0 --port $PORT` on a Python host, then use that public base URL in the web app. The API currently allows cross-origin browser requests. If you later restrict CORS, add the Vercel frontend origin.
- **Streamlit Community Cloud ($0 / No Credit Card):**
  1. Push `TraceFold/` to your public GitHub repository (`Sivareddy317/TraceFold`).
  2. Sign in to [share.streamlit.io](https://share.streamlit.io), click **Create app**, select branch `main`, and set **Main file path** to `app.py`.
  3. Click **Deploy**. Tabs 1 and 3 run in-process on CPU; Tab 2 reports Ollama unavailable unless you configure a reachable Ollama server.
- **Railway:** If deploying FastAPI there, set the custom start command to `uvicorn api.main:app --host 0.0.0.0 --port $PORT` and generate a public domain to expose `/docs` and `/analyze/pair`. Check the current plan limits before relying on it for a resume link.

---

## 🔌 REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service status, calibrated thresholds, and Ollama reachability. |
| `POST` | `/canonicalize` | Returns the 5-rule AST canonicalized Python source for an input snippet. |
| `POST` | `/analyze/pair` | Scores `(source_code, suspect_code)` across all 5 metrics + Evidence Band + DFG nodes. |
| `POST` | `/analyze/batch` | Scans all top-level functions across uploaded reference and suspect `.py` modules. |
| `POST` | `/launder` | Generates a live `shallow` or `deep` rewrite via Ollama and returns its provenance score. |

Example `curl` request:
```bash
curl -X POST http://127.0.0.1:8000/analyze/pair   -H "Content-Type: application/json"   -d '{
    "source_code": "def add_all(xs):
    s = 0
    for i in range(len(xs)):
        s += xs[i]
    return s",
    "suspect_code": "def sum_items(arr):
    total = 0
    idx = 0
    while idx < len(arr):
        total = total + arr[idx]
        idx += 1
    return total"
  }'
```

---

## 📚 Documentation & Research Artifacts

- **Failure Mode Breakdown:** [`results/failure_report.md`](results/failure_report.md) — Categorized diagnostic breakdown of low-recall shallow rewrites (comprehension/generator collapsing, ternary conversions, tuple packing).
- **Ablation & Bootstrap Tables:** [`results/ablation_dev.csv`](results/ablation_dev.csv) & [`results/ablation_test.csv`](results/ablation_test.csv) — Full 24-configuration ablation matrix with 95% paired bootstrap confidence intervals ($B = 1,000$).
- **Cryptographic Integrity Manifest:** [`results/hashes.csv`](results/hashes.csv) — SHA-256 checksums for all frozen evaluation outputs.

---

## 📜 Roadmap

- [x] Deterministic 5-rule Python AST canonicalizer (`R1`–`R5`) and intra-procedural DFG-WL kernel
- [x] Multi-LLM empirical evaluation across Gemini and local `qwen2.5-coder:7b`
- [x] Modular `tracefold_core` package, FastAPI REST service, and 3-tab Streamlit UI
- [ ] Inter-procedural call-graph stitching for multi-function repository-level plagiarism detection
- [ ] Behavioral input-output fuzzing fallback for deep algorithmic/data-structure substitutions
- [ ] Tree-sitter multi-language canonicalization frontends (Java, C++, JavaScript)

---

## 🙌 Contributing & Citation

Contributions, bug reports, and additional language canonicalizers are welcome. Please run `python tests/test_tracefold.py` before opening a pull request and ensure `.env` files are never committed.

```bibtex
@inproceedings{tracefold2026,
  title     = {TraceFold: An Empirical Evaluation of AST Canonicalization and Graph-Based Code Provenance Against LLM-Assisted Code Laundering},
  author    = {Kakanuru, Siva Prasad Reddy and Project Team},
  booktitle = {Department of Computer Science and Engineering (AI \& ML), CBIT Proddatur},
  year      = {2026}
}
```
