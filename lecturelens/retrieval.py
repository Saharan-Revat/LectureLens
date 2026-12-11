"""Hybrid retrieval in Postgres: pgvector (meaning) + full-text search (exact terms),
fused with Reciprocal Rank Fusion.

Degrades instead of failing: if the embedding API is down or out of quota, we serve
keyword-only results and report `mode="keyword"` so it shows up in logs.
Every query is filtered by course_id, so one course's content can't leak into another.
"""

import logging
import os
from dataclasses import dataclass

import numpy as np
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

from .embeddings import embed_query
from .ingest.math_text import canonicalize

log = logging.getLogger(__name__)

CANDIDATES = 30
RRF_K = 60
# Eval (scripts/eval_retrieval.py): equal-weight fusion hurt ranking (MRR 0.75 vs 0.95
# dense-only); keyword at 0.25 keeps hit@5 = 1.00 and still catches exact terms.
KEYWORD_WEIGHT = 0.25

_pool: ConnectionPool | None = None


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            os.environ["DATABASE_URL"], min_size=1, max_size=5,
            configure=register_vector, kwargs={"connect_timeout": 10}, open=True,
        )
    return _pool


@dataclass
class Hit:
    id: str
    source_type: str
    source_title: str
    lecture: str | None
    youtube_id: str | None
    start_sec: float | None
    page: int | None
    url: str
    text: str
    score: float


FIELDS = "id, source_type, source_title, lecture, youtube_id, start_sec, page, url, text"

KEYWORD_SQL = f"""
SELECT {FIELDS} FROM chunks
WHERE course_id = %(course)s AND tsv @@ q
ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %(n)s
"""
# websearch_to_tsquery ANDs every word, which is too strict for natural questions;
# OR the lexemes instead and let ranking sort it out.
KEYWORD_FROM = "FROM chunks, (SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS q) qq"
KEYWORD_SQL = KEYWORD_SQL.replace("FROM chunks", KEYWORD_FROM, 1)

DENSE_SQL = f"""
SELECT {FIELDS} FROM chunks
WHERE course_id = %(course)s AND embedding IS NOT NULL
ORDER BY embedding <=> %(v)s LIMIT %(n)s
"""


def search(query: str, course_id: str, k: int = 6) -> tuple[list[Hit], str]:
    """Return top-k hits and the mode used: 'hybrid' or 'keyword'."""
    q = canonicalize(query)
    with pool().connection() as conn:
        kw = conn.execute(KEYWORD_SQL, {"q": q, "course": course_id, "n": CANDIDATES}).fetchall()
        dense, mode = [], "hybrid"
        try:
            v = np.array(embed_query(q))
            dense = conn.execute(DENSE_SQL, {"v": v, "course": course_id, "n": CANDIDATES}).fetchall()
        except Exception as e:  # quota, network, missing key: degrade, don't fail
            log.warning("dense retrieval unavailable, keyword only: %s", str(e)[:200])
            mode = "keyword"

    scores, rows = {}, {}
    kw_weight = KEYWORD_WEIGHT if dense else 1.0  # keyword-only when degraded
    for ranking, w in ((kw, kw_weight), (dense, 1.0)):
        for rank, row in enumerate(ranking):
            rows[row[0]] = row
            scores[row[0]] = scores.get(row[0], 0) + w / (RRF_K + rank + 1)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [Hit(*rows[i], score=round(scores[i], 4)) for i in top], mode
