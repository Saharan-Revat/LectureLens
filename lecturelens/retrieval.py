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
import psycopg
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
            configure=register_vector,
            # Neon (serverless Postgres) drops idle connections: test each one before
            # handing it out, recycle idle ones early, and keep TCP keepalives on
            check=ConnectionPool.check_connection, max_idle=120, max_lifetime=1800,
            kwargs={"connect_timeout": 10, "keepalives": 1, "keepalives_idle": 30}, open=True,
        )
    return _pool


def run_query(sql: str, params: dict, attempts: int = 2) -> list[tuple]:
    """Execute with one retry on a dropped connection (the pool replaces it)."""
    for i in range(attempts):
        try:
            with pool().connection() as conn:
                return conn.execute(sql, params).fetchall()
        except psycopg.OperationalError as e:
            if i == attempts - 1:
                raise
            log.warning("db connection dropped, retrying: %s", str(e)[:120])
    return []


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

# Optional lecture filter: NULL = whole course, else only these lecture numbers.
LECTURE_FILTER = "AND (%(lectures)s::text[] IS NULL OR lecture = ANY(%(lectures)s))"

KEYWORD_SQL = f"""
SELECT {FIELDS} FROM chunks, (SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS q) qq
WHERE course_id = %(course)s AND tsv @@ q {LECTURE_FILTER}
ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %(n)s
"""
# (plainto_tsquery ANDs every word, too strict for natural questions: we OR the
# lexemes instead and let ranking sort it out.)

DENSE_SQL = f"""
SELECT {FIELDS} FROM chunks
WHERE course_id = %(course)s AND embedding IS NOT NULL {LECTURE_FILTER}
ORDER BY embedding <=> %(v)s LIMIT %(n)s
"""

# The caption chunk playing at a given moment of a lecture (chunks overlap, so take
# the one that started most recently before that time).
AT_TIME_SQL = f"""
SELECT {FIELDS} FROM chunks
WHERE course_id = %(course)s AND lecture = %(lecture)s AND source_type = 'video'
  AND start_sec <= %(t)s AND end_sec >= %(t)s - 30
ORDER BY start_sec DESC LIMIT 2
"""

CONTEXT_WEIGHT = 0.5  # boost for lectures cited in the previous answer


def _ranked(q: str, v, course_id: str, lectures: list[str] | None) -> tuple[list, list]:
    p = {"q": q, "v": v, "course": course_id, "n": CANDIDATES, "lectures": lectures}
    kw = run_query(KEYWORD_SQL, p)
    dense = run_query(DENSE_SQL, p) if v is not None else []
    return kw, dense


def search(query: str, course_id: str, k: int = 6, *, lecture: str | None = None,
           at_sec: float | None = None, context_lectures: list[str] | None = None) -> tuple[list[Hit], str]:
    """Return top-k hits and the mode used: 'hybrid' or 'keyword'.

    lecture:           the student named a lecture -> search only inside it
    at_sec:            ...and a moment in it -> that caption chunk is pinned first
    context_lectures:  lectures cited in the previous answer -> ranked higher, not exclusive
    """
    q = canonicalize(query)
    # embed first, outside any DB connection: don't hold a connection during an API call
    v, mode = None, "hybrid"
    try:
        v = np.array(embed_query(q))
    except Exception as e:  # quota, network, missing key: degrade, don't fail
        log.warning("dense retrieval unavailable, keyword only: %s", str(e)[:200])
        mode = "keyword"

    rankings = []  # (rows, weight)
    if lecture:
        kw, dense = _ranked(q, v, course_id, [lecture])
        rankings += [(kw, KEYWORD_WEIGHT if dense else 1.0), (dense, 1.0)]
    else:
        kw, dense = _ranked(q, v, course_id, None)
        rankings += [(kw, KEYWORD_WEIGHT if dense else 1.0), (dense, 1.0)]
        if context_lectures:
            ckw, cdense = _ranked(q, v, course_id, context_lectures)
            rankings += [(cdense or ckw, CONTEXT_WEIGHT)]

    scores, rows = {}, {}
    for ranking, w in rankings:
        for rank, row in enumerate(ranking):
            rows[row[0]] = row
            scores[row[0]] = scores.get(row[0], 0) + w / (RRF_K + rank + 1)
    top = sorted(scores, key=scores.get, reverse=True)[:k]

    pinned = []
    if lecture and at_sec is not None:
        pinned = run_query(AT_TIME_SQL, {"course": course_id, "lecture": lecture, "t": at_sec})
        pinned = list(reversed(pinned))  # chronological
    pinned_ids = [r[0] for r in pinned]
    for r in pinned:
        rows[r[0]] = r
    ordered = pinned_ids + [i for i in top if i not in pinned_ids]
    return [Hit(*rows[i], score=round(scores.get(i, 1.0), 4)) for i in ordered[:k]], mode


def lecture_titles(course_id: str) -> dict[str, str]:
    global _titles
    if _titles is None:
        rows = run_query("SELECT DISTINCT lecture, source_title FROM chunks WHERE course_id = %(c)s AND lecture IS NOT NULL",
                         {"c": course_id})
        _titles = dict(rows)
    return _titles


_titles: dict[str, str] | None = None
