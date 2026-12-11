"""Gemini embeddings with batching, retry/backoff and a local disk cache.

The free tier is rate-limited, so: batch requests, back off exponentially on 429/5xx,
and cache vectors by content hash so a re-run (or a crash halfway) never pays twice.
"""

import functools
import hashlib
import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
DIM = 768
BATCH = 50
CACHE = "data/cache/embeddings.jsonl"

_client = None


def client():
    global _client
    if _client is None:
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Set GEMINI_API_KEY in .env (free key: https://aistudio.google.com/apikey)")
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def content_hash(text: str) -> str:
    return hashlib.sha256(f"{MODEL}|{DIM}|{text}".encode()).hexdigest()


def _load_cache() -> dict:
    cache = {}
    if os.path.exists(CACHE):
        for line in open(CACHE):
            row = json.loads(line)
            cache[row["h"]] = row["v"]
    return cache


def _embed_call(texts: list[str], task: str) -> list[list[float]]:
    for attempt in range(6):
        try:
            res = client().models.embed_content(
                model=MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=DIM),
            )
            return [e.values for e in res.embeddings]
        except Exception as e:  # google-genai raises APIError subclasses
            code = getattr(e, "code", None)
            if code == 429 and "PerDay" in str(e):
                # daily quota: retrying for minutes is pointless; cached work is kept
                raise RuntimeError("Gemini daily embedding quota reached; rerun after reset "
                                   "(already-embedded chunks are cached).") from None
            if code in (429, 500, 503) and attempt < 5:
                wait = min(60, 2 ** attempt * 2)
                print(f"  embed retry in {wait}s ({code})")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


def embed_documents(texts: list[str]) -> list[list[float]]:
    cache = _load_cache()
    hashes = [content_hash(t) for t in texts]
    todo = [i for i, h in enumerate(hashes) if h not in cache]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "a") as f:
        for s in range(0, len(todo), BATCH):
            idx = todo[s : s + BATCH]
            vecs = _embed_call([texts[i] for i in idx], "RETRIEVAL_DOCUMENT")
            for i, v in zip(idx, vecs):
                cache[hashes[i]] = v
                f.write(json.dumps({"h": hashes[i], "v": v}) + "\n")
            print(f"  embedded {min(s + BATCH, len(todo))}/{len(todo)}")
    return [cache[h] for h in hashes]


def cached_vectors(texts: list[str]) -> list[list[float] | None]:
    """Vectors already in the local cache (None for misses); never calls the API."""
    cache = _load_cache()
    return [cache.get(content_hash(t)) for t in texts]


@functools.lru_cache(maxsize=2000)
def _embed_query_cached(text: str) -> tuple[float, ...]:
    return tuple(_embed_call([text], "RETRIEVAL_QUERY")[0])


def embed_query(text: str) -> list[float]:
    # queries share the daily embedding quota with ingestion; repeats cost nothing
    return list(_embed_query_cached(text.strip().lower()))
