"""
Ollama LLM Integration
-----------------------
Sends structured prompts to a local Ollama instance and parses the response.
Default model: llama3 (override with OLLAMA_MODEL env var).
"""

import json
import logging
import os
import re
import time
from typing import Dict, Any, List

import httpx

logger = logging.getLogger(__name__)

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

_EMPTY_RESPONSE: Dict[str, Any] = {
    "steps": [],
    "causes": [],
    "confidence": 0.0,
    "summary": "LLM unavailable – showing retrieved context only.",
    "raw": "",
}


# --------------------------------------------------------------------------- #
# Prompt builder                                                               #
# --------------------------------------------------------------------------- #

def build_prompt(query: str, context: str) -> str:
    """
    Build a structured prompt that instructs the model to return JSON only.

    Args:
        query:   The user's issue description.
        context: Aggregated context from RAG, memory, and optionally Firecrawl.
    """
    return f"""You are an expert IT support engineer. Your task is to diagnose and provide structured troubleshooting guidance.

ISSUE:
{query}

CONTEXT (from internal logs, memory, and external sources):
{context}

Respond ONLY with a valid JSON object. Do NOT include markdown fences or any text outside the JSON.

Required JSON structure:
{{
  "causes": ["<likely cause 1>", "<likely cause 2>"],
  "steps": [
    {{"step": 1, "action": "<action description>", "expected_result": "<what should happen>"}},
    {{"step": 2, "action": "<action description>", "expected_result": "<what should happen>"}}
  ],
  "summary": "<one-sentence summary of the fix>",
  "confidence": <float between 0 and 1>
}}

Rules:
- Provide 2-5 likely causes.
- Provide 3-8 clear, actionable troubleshooting steps.
- Confidence should reflect how certain you are given the context (0 = wild guess, 1 = certain).
- Be specific, technical, and accurate.
"""


# --------------------------------------------------------------------------- #
# Ollama caller                                                                #
# --------------------------------------------------------------------------- #

async def call_ollama(query: str, context: str) -> Dict[str, Any]:
    """
    Call the local Ollama API with the constructed prompt.

    Returns a structured dict with: causes, steps, summary, confidence, latency_ms.
    Falls back gracefully if Ollama is not available.
    """
    prompt = build_prompt(query, context)
    start = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{OLLAMA_BASE}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.2,   # low temp for factual/structured output
                        "top_p": 0.9,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = data.get("response", "")
            latency_ms = round((time.perf_counter() - start) * 1000, 2)

            parsed = _parse_json_response(raw_text)
            parsed["raw"] = raw_text
            parsed["latency_ms"] = latency_ms
            parsed["model"] = OLLAMA_MODEL
            logger.info(
                "Ollama responded in %.0f ms (model=%s, confidence=%.2f).",
                latency_ms, OLLAMA_MODEL, parsed.get("confidence", 0),
            )
            return parsed

    except httpx.ConnectError:
        logger.warning(
            "Ollama not reachable at %s. Is it running? (ollama serve)", OLLAMA_BASE
        )
    except httpx.HTTPStatusError as e:
        logger.warning("Ollama HTTP error %s: %s", e.response.status_code, e.response.text[:200])
    except Exception as e:
        logger.exception("Unexpected Ollama error: %s", e)

    fallback = dict(_EMPTY_RESPONSE)
    fallback["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    fallback["model"] = OLLAMA_MODEL
    # Generate a rule-based fallback using context
    if context:
        fallback.update(_rule_based_fallback(query, context))
    return fallback


async def list_models() -> List[str]:
    """Return available models from local Ollama instance."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{OLLAMA_BASE}/api/tags")
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return []


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _parse_json_response(text: str) -> Dict[str, Any]:
    """Extract and parse JSON from an Ollama response string."""
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?", "", text).strip()

    # Find the first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            return _validate_structure(data)
        except json.JSONDecodeError:
            pass

    logger.warning("Could not parse JSON from Ollama response; using fallback.")
    return dict(_EMPTY_RESPONSE)


def _validate_structure(data: Dict) -> Dict:
    """Ensure all required keys exist with correct types."""
    return {
        "causes": data.get("causes") if isinstance(data.get("causes"), list) else [],
        "steps": _normalise_steps(data.get("steps", [])),
        "summary": str(data.get("summary", "")),
        "confidence": float(data.get("confidence", 0.5)),
    }


def _normalise_steps(steps) -> List[Dict]:
    """Accept both list-of-dicts and list-of-strings from the model."""
    normalised = []
    for i, s in enumerate(steps, 1):
        if isinstance(s, dict):
            normalised.append({
                "step": s.get("step", i),
                "action": s.get("action", str(s)),
                "expected_result": s.get("expected_result", ""),
            })
        elif isinstance(s, str):
            normalised.append({"step": i, "action": s, "expected_result": ""})
    return normalised


def _rule_based_fallback(query: str, context: str) -> Dict:
    """
    Very basic fallback when Ollama is unavailable.
    Extracts solution text from context and wraps in the expected structure.
    """
    lines = [line.strip() for line in context.split("\n") if line.strip()]
    steps = []
    causes = ["Unable to determine without LLM – please review context manually."]
    for i, line in enumerate(lines[:6], 1):
        if len(line) > 15:
            steps.append({"step": i, "action": line, "expected_result": ""})
    return {
        "causes": causes,
        "steps": steps,
        "summary": f"Context retrieved for: {query[:80]}",
        "confidence": 0.3,
    }
