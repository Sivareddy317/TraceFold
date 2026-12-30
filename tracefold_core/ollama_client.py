"""Configurable Local/Remote Ollama Client for Live Adversarial Laundering Tests."""

from __future__ import annotations

import ast
import json
import os
import re
import textwrap
import urllib.error
import urllib.request

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")


def check_ollama_health(base_url: str | None = None, timeout: float = 2.5) -> tuple[bool, list[str]]:
    """Return (is_reachable, installed_model_names) for the configured Ollama server."""
    url = (base_url or DEFAULT_OLLAMA_URL).rstrip("/") + "/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


def launder_code_with_ollama(
    source_code: str,
    mode: str = "shallow",
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = 120,
) -> str:
    """Generate a shallow or deep rewrite via Ollama and verify valid Python syntax."""
    target_model = model or DEFAULT_OLLAMA_MODEL
    endpoint = (base_url or DEFAULT_OLLAMA_URL).rstrip("/") + "/api/generate"

    if mode == "shallow":
        prompt = (
            "Rewrite this Python function to evade text/token plagiarism checkers: "
            "rename identifiers, change loop/branch idioms, reorder independent statements. "
            "Keep the exact same core algorithm and behavior. Keep parameter order. "
            "Return ONLY the complete function in one ```python block.\n\n"
            f"```python\n{source_code}\n```"
        )
    elif mode == "deep":
        prompt = (
            "Rewrite this Python function using a fundamentally different algorithm or data structure "
            "while keeping identical behavior and parameter order. "
            "Return ONLY the complete function in one ```python block.\n\n"
            f"```python\n{source_code}\n```"
        )
    else:
        raise ValueError(f"Unsupported laundering mode: {mode!r}. Expected 'shallow' or 'deep'.")

    payload = json.dumps(
        {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.4},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    raw = data.get("response", "")
    match = re.search(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.DOTALL)
    cleaned = (match.group(1) if match else raw).strip()
    ast.parse(textwrap.dedent(cleaned))
    return cleaned
