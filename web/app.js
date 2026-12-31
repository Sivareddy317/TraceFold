const DEMO_PRESETS = {
  "1. Shallow Laundering Copy (High-Confidence Derivation)": {
    description: "Renames identifiers, lowers nested range loops to while loops, and flips comparison direction.",
    src: `def has_close_elements(numbers: list[float], threshold: float) -> bool:
    for idx in range(len(numbers)):
        for idx2 in range(len(numbers)):
            if idx != idx2:
                distance = abs(numbers[idx] - numbers[idx2])
                if distance < threshold:
                    return True
    return False`,
    sus: `def check_nearby_values(vals, limit):
    i = 0
    while i < len(vals):
        j = 0
        while j < len(vals):
            if i != j:
                if limit > abs(vals[i] - vals[j]):
                    return True
            j += 1
        i += 1
    return False`
  },
  "2. Hard Negative: Primality Test (Convergence Ambiguity Band)": {
    description: "Trial division (is_prime) vs 6k +/- 1 wheel optimization (check_prime).",
    src: `def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True`,
    sus: `def check_prime(num):
    if num < 2:
        return False
    if num < 4:
        return True
    if num % 2 == 0 or num % 3 == 0:
        return False
    k = 5
    while k * k <= num:
        if num % k == 0 or num % (k + 2) == 0:
            return False
        k += 6
    return True`
  },
  "3. Deep Algorithmic Substitution (Low Provenance Overlap)": {
    description: "Replaces O(n^2) nested loops with sorted() + adjacent pair scan.",
    src: `def has_close_elements(numbers: list[float], threshold: float) -> bool:
    for idx in range(len(numbers)):
        for idx2 in range(len(numbers)):
            if idx != idx2:
                distance = abs(numbers[idx] - numbers[idx2])
                if distance < threshold:
                    return True
    return False`,
    sus: `def has_close_elements_sorted(numbers: list[float], threshold: float) -> bool:
    ordered = sorted(numbers)
    for left, right in zip(ordered, ordered[1:]):
        if right - left < threshold:
            return True
    return False`
  }
};

const SAMPLE_REF = `def has_close_elements(numbers, threshold):
    for idx in range(len(numbers)):
        for idx2 in range(len(numbers)):
            if idx != idx2:
                distance = abs(numbers[idx] - numbers[idx2])
                if distance < threshold:
                    return True
    return False

def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True
`;

const SAMPLE_SUS = `def check_nearby_values(vals, limit):
    i = 0
    while i < len(vals):
        j = 0
        while j < len(vals):
            if i != j:
                if limit > abs(vals[i] - vals[j]):
                    return True
            j += 1
        i += 1
    return False

def verify_prime_wheel(num):
    if num < 2:
        return False
    if num < 4:
        return True
    if num % 2 == 0 or num % 3 == 0:
        return False
    k = 5
    while k * k <= num:
        if num % k == 0 or num % (k + 2) == 0:
            return False
        k += 6
    return True
`;

const STORAGE_KEY = "tracefold_api_url";
let lastBatchRows = [];

function getApiUrl() {
  const saved = localStorage.getItem(STORAGE_KEY) || "";
  const deployedDefault = window.location.hostname.endsWith(".vercel.app") ? window.location.origin : "";
  return (saved || deployedDefault).trim().replace(/\/+$/, "");
}

function setClock() {
  const now = new Date();
  document.getElementById("sessionClock").textContent =
    "Session: " + now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: true });
}

async function pingApi() {
  const url = getApiUrl();
  const dot = document.getElementById("apiDot");
  const statusEl = document.getElementById("apiStatusText");
  const modeEl = document.getElementById("apiModeText");
  document.getElementById("apiUrlInput").value = url;

  if (!url) {
    dot.className = "dot dot-warn";
    statusEl.textContent = "Browser Fallback Mode";
    modeEl.textContent = "Set FastAPI URL for full AST/DFG-WL scoring";
    return;
  }

  try {
    const res = await fetch(`${url}/health`, { signal: AbortSignal.timeout(4000) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    dot.className = "dot dot-ok";
    statusEl.textContent = "FastAPI Connected";
    modeEl.textContent = url;
  } catch {
    dot.className = "dot dot-warn";
    statusEl.textContent = "API Waking / Offline";
    modeEl.textContent = "Using instant fallback until API responds";
  }
}

function tokenizeNormalized(code) {
  const keywords = new Set(["def", "return", "if", "elif", "else", "for", "while", "in", "not", "and", "or", "True", "False", "None"]);
  const raw = code.match(/[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|==|!=|<=|>=|[()\[\]:,+\-*/<>]/g) || [];
  return raw.map((t) => {
    if (keywords.has(t)) return t;
    if (/^[A-Za-z_]/.test(t)) return "ID";
    if (/^\d/.test(t)) return "NUM";
    return t;
  });
}

function ngramJaccard(a, b, n = 3) {
  const makeGrams = (toks) => {
    if (toks.length < n) return new Set(toks);
    const s = new Set();
    for (let i = 0; i <= toks.length - n; i++) s.add(toks.slice(i, i + n).join("|"));
    return s;
  };
  const ga = makeGrams(a);
  const gb = makeGrams(b);
  const inter = [...ga].filter((x) => gb.has(x)).length;
  const union = new Set([...ga, ...gb]).size || 1;
  return Number((inter / union).toFixed(4));
}

function localFallbackPair(src, sus) {
  const tokCanon = ngramJaccard(tokenizeNormalized(src), tokenizeNormalized(sus), 3);
  const tokRaw = ngramJaccard(src.split(/\s+/), sus.split(/\s+/), 3);
  return {
    src_v1: "Exact AST canonicalization requires the FastAPI backend.",
    sus_v1: "Exact AST canonicalization requires the FastAPI backend.",
    tok3_raw: tokRaw,
    tok3n_canon: tokCanon,
    verdict: "OFFLINE TOKEN ESTIMATE ONLY",
    alert_level: "warning",
    explanation: "This lightweight browser demo reports normalized token overlap only. It does not run TraceFold’s 5-rule AST canonicalizer, DFG-WL kernel, or evidence-band classifier. Connect FastAPI for authoritative results.",
    _engine: "Browser Fallback"
  };
}

function renderPairResult(res) {
  const isFallback = res._engine === "Browser Fallback";
  const banner = document.getElementById("verdictBanner");
  banner.className = `verdict ${res.alert_level || "success"}`;
  banner.replaceChildren();
  const verdict = document.createElement("strong");
  verdict.textContent = res.verdict;
  banner.append(verdict, document.createTextNode(` — ${res.explanation}`));
  banner.classList.remove("hidden");

  document.querySelector("#metricsGrid .metric:nth-child(1) .m-label").textContent = isFallback ? "Approx. normalized token overlap" : "tok3n_canon (v1)";
  document.querySelector("#metricsGrid .metric:nth-child(2) .m-label").textContent = "DFG-WL h=1 (v1)";
  document.querySelector("#metricsGrid .metric:nth-child(3) .m-label").textContent = "DFG-WL h=3 (v1)";
  document.getElementById("mTokCanon").textContent = Number(res.tok3n_canon).toFixed(3);
  document.getElementById("mTokDelta").textContent = isFallback ? "Approximate only; not calibrated" : `${(res.tok3n_canon - res.tok3_raw) >= 0 ? "+" : ""}${(res.tok3n_canon - res.tok3_raw).toFixed(3)} vs raw`;
  document.getElementById("mDfgH1").textContent = isFallback ? "API required" : Number(res.dfg_canon_h1).toFixed(3);
  document.getElementById("mDfgH3").textContent = isFallback ? "API required" : Number(res.dfg_canon_h3).toFixed(3);
  document.getElementById("mDfgDelta").textContent = isFallback ? "Not computed offline" : `${(res.dfg_canon_h3 - res.dfg_raw_h3) >= 0 ? "+" : ""}${(res.dfg_canon_h3 - res.dfg_raw_h3).toFixed(3)} vs raw`;
  document.getElementById("mTokRaw").textContent = isFallback ? "—" : Number(res.tok3_raw).toFixed(3);
  document.getElementById("mDfgRaw").textContent = isFallback ? "API required" : Number(res.dfg_raw_h3).toFixed(3);

  document.getElementById("advisoryText").textContent = isFallback
    ? "Browser fallback: normalized token overlap estimate only. No AST canonicalization, DFG-WL scores, or official evidence band were computed."
    : `Advisory Reference: ${res.advisory_reference_algo} (${Number(res.advisory_reference_sim).toFixed(3)}) · Engine: ${res._engine || "FastAPI"}`;
  document.getElementById("srcCanonOut").textContent = res.src_v1;
  document.getElementById("susCanonOut").textContent = res.sus_v1;
  document.getElementById("canonCard").classList.remove("hidden");
  document.getElementById("engineUsedNote").textContent = isFallback ? "Approximate browser estimate; connect FastAPI for actual TraceFold scoring." : `Scored via ${res._engine || "FastAPI"}`;
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });
}

function initPresets() {
  const sel = document.getElementById("presetSelect");
  Object.keys(DEMO_PRESETS).forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    sel.appendChild(opt);
  });

  const applyPreset = () => {
    const p = DEMO_PRESETS[sel.value];
    document.getElementById("presetDesc").textContent = p.description;
    document.getElementById("srcCode").value = p.src;
    document.getElementById("susCode").value = p.sus;
    document.getElementById("ollamaSource").value = p.src;
  };
  sel.addEventListener("change", applyPreset);
  applyPreset();
}

function extractTopLevelDefs(source) {
  const lines = source.split(/\r?\n/);
  const starts = [];
  lines.forEach((line, index) => {
    const match = /^def\s+([A-Za-z_][A-Za-z0-9_]*)\b/.exec(line);
    if (match) starts.push({ name: match[1], line: index });
  });
  return starts.map((item, index) => {
    const endLine = starts[index + 1]?.line ?? lines.length;
    return { name: item.name, code: lines.slice(item.line, endLine).join("\n").trim() };
  });
}

function renderBatchTable(rows) {
  lastBatchRows = rows;
  const isFallback = rows.some((row) => row._engine === "Browser Fallback");
  document.getElementById("thTok").textContent = isFallback ? "Approx. token overlap" : "tok3n_canon";
  document.getElementById("thDfg1").textContent = "dfg_canon_h1";
  document.getElementById("thDfg3").textContent = "dfg_canon_h3";
  document.getElementById("thEvidence").textContent = isFallback ? "Status" : "Evidence Band";
  const tbody = document.querySelector("#batchTable tbody");
  tbody.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    const values = [
      r["Suspect Function"],
      r["Reference Function"],
      Number.isFinite(r.tok3n_canon) ? r.tok3n_canon.toFixed(4) : "—",
      isFallback ? "API required" : (Number.isFinite(r.dfg_canon_h1) ? r.dfg_canon_h1.toFixed(4) : "—"),
      isFallback ? "API required" : (Number.isFinite(r.dfg_canon_h3) ? r.dfg_canon_h3.toFixed(4) : "—"),
      r["Evidence Band"]
    ];
    values.forEach((value, index) => {
      const cell = document.createElement("td");
      if (index < 2) {
        const code = document.createElement("code");
        code.textContent = value ?? "";
        cell.append(code);
      } else {
        cell.textContent = value ?? "";
      }
      tr.append(cell);
    });
    tbody.appendChild(tr);
  });
  document.getElementById("batchResultsCard").classList.remove("hidden");
  document.getElementById("downloadCsvBtn").classList.remove("hidden");
}

document.addEventListener("DOMContentLoaded", () => {
  setClock();
  initTabs();
  initPresets();
  pingApi();

  document.getElementById("saveApiBtn").addEventListener("click", () => {
    const val = document.getElementById("apiUrlInput").value.trim().replace(/\/+$/, "");
    localStorage.setItem(STORAGE_KEY, val);
    pingApi();
  });

  document.getElementById("clearApiBtn").addEventListener("click", () => {
    localStorage.removeItem(STORAGE_KEY);
    pingApi();
  });

  document.getElementById("srcFileInput").addEventListener("change", async (e) => {
    if (e.target.files[0]) document.getElementById("srcCode").value = await e.target.files[0].text();
  });
  document.getElementById("susFileInput").addEventListener("change", async (e) => {
    if (e.target.files[0]) document.getElementById("susCode").value = await e.target.files[0].text();
  });

  document.getElementById("analyzeBtn").addEventListener("click", async () => {
    const source_code = document.getElementById("srcCode").value;
    const suspect_code = document.getElementById("susCode").value;
    const apiUrl = getApiUrl();

    if (apiUrl) {
      try {
        const res = await fetch(`${apiUrl}/analyze/pair`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source_code, suspect_code, include_graph_details: false }),
          signal: AbortSignal.timeout(30000)
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        data._engine = "FastAPI /analyze/pair";
        renderPairResult(data);
        return;
      } catch (err) {
        document.getElementById("engineUsedNote").textContent = `API fallback (${err.message})`;
      }
    }
    renderPairResult(localFallbackPair(source_code, suspect_code));
  });

  document.getElementById("launderBtn").addEventListener("click", async () => {
    const apiUrl = getApiUrl();
    const note = document.getElementById("ollamaNote");
    if (!apiUrl) {
      note.textContent = "Set a FastAPI URL with a reachable Ollama tunnel to run /launder.";
      return;
    }
    note.textContent = "Running live Ollama rewrite...";
    try {
      const res = await fetch(`${apiUrl}/launder`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_code: document.getElementById("ollamaSource").value,
          mode: document.getElementById("launderMode").value,
          model: document.getElementById("ollamaModel").value
        })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Launder request failed");
      const v = document.getElementById("launderVerdict");
      v.className = `verdict ${data.analysis.alert_level || "success"}`;
      v.innerHTML = `<strong>${data.analysis.verdict}</strong> — ${data.analysis.explanation}`;
      document.getElementById("launderOrigOut").textContent = document.getElementById("ollamaSource").value;
      document.getElementById("launderRewOut").textContent = data.rewritten_code;
      document.getElementById("launderResultCard").classList.remove("hidden");
      note.textContent = "Completed.";
    } catch (err) {
      note.textContent = err.message;
    }
  });

  const runBatchScan = async (refFilesList, susFileItem) => {
    const apiUrl = getApiUrl();
    if (apiUrl) {
      try {
        const res = await fetch(`${apiUrl}/analyze/batch`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reference_files: refFilesList, suspect_file: susFileItem }),
          signal: AbortSignal.timeout(30000)
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        renderBatchTable(data.results || []);
        return;
      } catch {
        // fall through to local scan
      }
    }
    const refs = refFilesList.flatMap((f) => extractTopLevelDefs(f.content).map((fn) => ({ file: f.filename, ...fn })));
    const suss = extractTopLevelDefs(susFileItem.content);
    const rows = [];
    for (const s of suss) {
      for (const r of refs) {
        const est = localFallbackPair(r.code, s.code);
        rows.push({
          "Suspect Function": s.name,
          "Reference Function": r.name,
          tok3n_canon: est.tok3n_canon,
          dfg_canon_h1: null,
          dfg_canon_h3: null,
          "Evidence Band": "API required for official evidence band",
          _engine: "Browser Fallback"
        });
      }
    }
    rows.sort((a, b) => b.tok3n_canon - a.tok3n_canon);
    renderBatchTable(rows);
  };

  document.getElementById("loadSampleBatchBtn").addEventListener("click", () => {
    runBatchScan(
      [{ filename: "reference.py", content: SAMPLE_REF }],
      { filename: "suspect.py", content: SAMPLE_SUS }
    );
  });

  document.getElementById("scanBatchBtn").addEventListener("click", async () => {
    const refInput = document.getElementById("refFilesInput").files;
    const susInput = document.getElementById("susFileBatchInput").files[0];
    if (!refInput.length || !susInput) {
      alert("Select at least one reference .py file and one suspect .py file (or click Load Sample Pair).");
      return;
    }
    const refFilesList = await Promise.all(
      [...refInput].map(async (f) => ({ filename: f.name, content: await f.text() }))
    );
    const susFileItem = { filename: susInput.name, content: await susInput.text() };
    runBatchScan(refFilesList, susFileItem);
  });

  document.getElementById("downloadCsvBtn").addEventListener("click", () => {
    if (!lastBatchRows.length) return;
    const headers = Object.keys(lastBatchRows[0]);
    const csv = [
      headers.join(","),
      ...lastBatchRows.map((r) => headers.map((h) => JSON.stringify(r[h] ?? "")).join(","))
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "tracefold_provenance_audit.csv";
    a.click();
  });
});
