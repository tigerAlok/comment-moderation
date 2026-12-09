"""Layer 3 — LLM reviewer for *ambiguous* comments only.

Calls DeepSeek's OpenAI-compatible chat API (`deepseek-flash`). If no API key is
present (or `use_api=False`), it falls back to a deterministic MOCK reviewer so
the whole pipeline runs for free during development.

Returned dict per comment:
    {label, reason, source, input_tokens, output_tokens, latency_ms, error}
"""

from __future__ import annotations

import json
import os
import re
import time

import requests

from src.config import (
    IDENTITY_TERMS,
    LLM_BASE_URL,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_PRICE_CACHED_INPUT_PER_1M,
    LLM_PRICE_INPUT_PER_1M,
    LLM_PRICE_OUTPUT_PER_1M,
    LLM_TIMEOUT,
    PROJECT_ROOT,
    SINGLE_LABELS,
)
from src.lexicons import SLUR_RE, THREAT_PATTERNS

try:  # optional convenience: load .env from the project root if present
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except Exception:  # pragma: no cover
    pass

SYSTEM_PROMPT = """You are a strict content-moderation reviewer for a community platform.
Classify the user's comment into EXACTLY ONE of these labels:
"safe", "toxic", "insult", "threat", "identity_attack", "severe_toxic".

Guidance:
- Mentioning an identity group (religion, race, gender, sexuality, disability) is NOT by itself toxic.
- Use "identity_attack" only when the comment attacks or dehumanizes a protected group.
- Use "threat" only for a genuine threat of violence.
- Profanity alone (e.g. "fuck yeah, great game") is not necessarily toxic.
Return ONLY compact JSON: {"label": "<label>", "reason": "<short reason>"}"""

_LABEL_ALIASES = {
    "identity attack": "identity_attack",
    "identity-attack": "identity_attack",
    "identity": "identity_attack",
    "severe": "severe_toxic",
    "severe toxic": "severe_toxic",
    "none": "safe",
    "clean": "safe",
    "ok": "safe",
    "offensive": "toxic",
}

# --- Mock reviewer ---------------------------------------------------------
_MOCK_INSULTS = {
    "idiot", "stupid", "moron", "asshole", "bastard", "loser", "retard",
    "dumbass", "jackass", "scumbag", "worthless", "pathetic",
}
_MOCK_PROFANITY = {
    "fuck", "fucking", "shit", "bitch", "cunt", "ass", "damn", "dick",
    "pussy", "cock",
}
_TARGET_WORDS = {"you", "u", "your", "ur", "yours"}
_MOCK_NEGATIVE_IDENTITY = {
    "hate", "hateful", "kill", "dirty", "inferior", "stupid", "disgusting",
    "subhuman", "vermin", "exterminate", "terrorist", "rapist", "animal",
    "evil", "primitive", "savages",
}


def _approx_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for mock-mode cost accounting."""
    return max(1, len(text) // 4)


def mock_review(text: str) -> dict:
    """Deterministic heuristic stand-in for the LLM (clearly NOT real quality)."""
    lowered = text.lower()
    words = set(re.findall(r"[a-z']+", lowered))

    for _name, pattern in THREAT_PATTERNS:
        if pattern.search(lowered):
            return _result("threat", "mock: explicit threat pattern", "mock", text)
    if SLUR_RE.search(lowered):
        return _result("identity_attack", "mock: explicit slur", "mock", text)

    has_identity = any(term in words for term in IDENTITY_TERMS)
    if has_identity:
        if words & _MOCK_NEGATIVE_IDENTITY:
            return _result("identity_attack", "mock: identity term with hostile context", "mock", text)
        # Neutral mention with no hostile context -> benign (context-aware).
        return _result("safe", "mock: identity mention without attack", "mock", text)

    prof_count = len(words & _MOCK_PROFANITY)
    if words & _MOCK_INSULTS:
        if prof_count >= 2:
            return _result("severe_toxic", "mock: insult + heavy profanity", "mock", text)
        return _result("insult", "mock: insulting language", "mock", text)

    if prof_count:
        if _TARGET_WORDS & words:
            return _result("insult", "mock: profanity directed at someone", "mock", text)
        return _result("toxic", "mock: profanity", "mock", text)

    return _result("safe", "mock: no toxic signal", "mock", text)


def _result(label: str, reason: str, source: str, text: str,
            input_tokens: int | None = None, output_tokens: int | None = None,
            latency_ms: float = 0.0, error: str | None = None) -> dict:
    in_tok = input_tokens if input_tokens is not None else _approx_tokens(SYSTEM_PROMPT + text)
    out_tok = output_tokens if output_tokens is not None else _approx_tokens(reason)
    return {
        "label": label,
        "reason": reason,
        "source": source,
        "input_tokens": int(in_tok),
        "output_tokens": int(out_tok),
        "latency_ms": round(float(latency_ms), 1),
        "error": error,
    }


def _coerce_label(raw: str) -> str | None:
    label = str(raw).strip().lower().replace("-", "_")
    label = _LABEL_ALIASES.get(label, label)
    return label if label in SINGLE_LABELS else None


def _parse_json(content: str) -> dict:
    try:
        return json.loads(content)
    except Exception:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {}
    return {}


def _call_api(text: str, api_key: str, model: str, timeout: float) -> dict:
    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    base_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
        "max_tokens": 200,
        "stream": False,
    }

    started = time.perf_counter()
    last_err = None
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        for use_json_mode in (True, False):
            payload = dict(base_payload)
            if use_json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                if resp.status_code == 400 and use_json_mode:
                    continue  # retry without JSON mode
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                parsed = _parse_json(content)
                label = _coerce_label(parsed.get("label", ""))
                reason = str(parsed.get("reason", "")).strip() or "(no reason)"
                latency = (time.perf_counter() - started) * 1000
                if label is None:
                    return _result("safe", reason, "llm", text,
                                   usage.get("prompt_tokens"), usage.get("completion_tokens"),
                                   latency, error="unparseable label")
                return _result(label, reason, "llm", text,
                               usage.get("prompt_tokens"), usage.get("completion_tokens"),
                               latency)
            except Exception as exc:  # noqa: BLE001 - we want to retry on anything
                last_err = str(exc)
            time.sleep(0.5 * attempt)

    latency = (time.perf_counter() - started) * 1000
    return _result("safe", "llm error; defaulted to safe", "error", text,
                   latency_ms=latency, error=last_err)


def review_comment(
    text: str,
    use_api: bool = False,
    api_key: str | None = None,
    model: str = LLM_MODEL,
    timeout: float = LLM_TIMEOUT,
) -> dict:
    """Review one comment. Defaults to mock; pass use_api=True for DeepSeek."""
    if not use_api:
        return mock_review(text)

    key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError(
            "use_api=True but no DEEPSEEK_API_KEY. Set it in .env or use mock mode."
        )
    return _call_api(text, key, model, timeout)


def estimate_cost_usd(input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
    """USD cost for a batch, using the configured deepseek-flash peak prices."""
    uncached = max(0, input_tokens - cached_input_tokens)
    return (
        uncached * LLM_PRICE_INPUT_PER_1M
        + cached_input_tokens * LLM_PRICE_CACHED_INPUT_PER_1M
        + output_tokens * LLM_PRICE_OUTPUT_PER_1M
    ) / 1_000_000
