"""LLM calls with provider failover: Gemini first, Groq if Gemini errors, times out
or is rate-limited. Each provider gets a short retry for transient errors; quota
errors skip straight to the next provider. Returns which provider answered so it
can be logged.
"""

import json
import logging
import os
import time
from dataclasses import dataclass

from google import genai
from google.genai import types
from groq import Groq

log = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TIMEOUT_S = 30


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    latency_ms: int


_gemini = _groq = None


def _gemini_call(system: str, user: str, model: str, as_json: bool) -> str:
    global _gemini
    _gemini = _gemini or genai.Client(
        api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000)
    )
    cfg = types.GenerateContentConfig(
        system_instruction=system, temperature=0.2,
        response_mime_type="application/json" if as_json else "text/plain",
    )
    return _gemini.models.generate_content(model=model, contents=user, config=cfg).text


def _groq_call(system: str, user: str, model: str, as_json: bool) -> str:
    global _groq
    _groq = _groq or Groq(api_key=os.environ["GROQ_API_KEY"], timeout=TIMEOUT_S, max_retries=0)
    res = _groq.chat.completions.create(
        model=model, temperature=0.2,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"} if as_json else None,
    )
    return res.choices[0].message.content


def _is_quota(e: Exception) -> bool:
    s = str(e)
    return getattr(e, "code", None) == 429 or getattr(e, "status_code", None) == 429 or "RESOURCE_EXHAUSTED" in s


def complete(system: str, user: str, *, fast: bool = False, as_json: bool = False) -> LLMResult:
    chain = [
        ("gemini", _gemini_call, GEMINI_FAST_MODEL if fast else GEMINI_MODEL),
        ("groq", _groq_call, GROQ_MODEL),
    ]
    if os.getenv("FORCE_PROVIDER_FAIL") == "gemini":  # for testing failover
        chain[0] = ("gemini", lambda *a: (_ for _ in ()).throw(RuntimeError("forced failure")), chain[0][2])
    errors = []
    for name, fn, model in chain:
        for attempt in range(2):
            t0 = time.perf_counter()
            try:
                text = fn(system, user, model, as_json)
                if as_json:
                    json.loads(text)  # malformed JSON counts as a failure -> retry/failover
                return LLMResult(text, name, model, int((time.perf_counter() - t0) * 1000))
            except Exception as e:
                errors.append(f"{name}: {str(e)[:150]}")
                log.warning("LLM %s/%s failed (attempt %d): %s", name, model, attempt + 1, str(e)[:200])
                if _is_quota(e):
                    break  # don't hammer a rate-limited provider; fail over now
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("all LLM providers failed: " + " | ".join(errors))
