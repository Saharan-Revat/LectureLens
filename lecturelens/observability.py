"""Query logging and feedback, written to Postgres.

Logging is best-effort and runs after the response is sent (FastAPI background
task), so a slow or failing log write never delays or breaks an answer.
Client IPs are stored only as a salted hash.
"""

import hashlib
import logging
import os
import time

from .retrieval import pool

log = logging.getLogger(__name__)
SALT = os.getenv("LOG_SALT", "lecturelens")


def client_hash(client: str) -> str:
    return hashlib.sha256(f"{SALT}|{client}".encode()).hexdigest()[:16]


def log_query(request_id: str, course_id: str, client: str, question: str, out: dict | None,
              cached: bool, error: str | None = None):
    out = out or {}
    meta = out.get("meta", {})
    try:
        with pool().connection() as conn:
            conn.execute(
                """INSERT INTO query_log (request_id, course_id, client_hash, question, language, search_query,
                       retrieval_mode, providers, answerable, status, cached, latency_ms, retrieved_ids, cited_ids, error)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (request_id, course_id, client_hash(client), question, out.get("language"),
                 meta.get("search_query"), meta.get("retrieval_mode"), meta.get("providers"),
                 out.get("answerable"), out.get("status"), cached, None if cached else meta.get("latency_ms"),
                 meta.get("retrieved_ids"), [c["chunk_id"] for c in out.get("citations", [])], error),
            )
    except Exception as e:
        log.warning("query log write failed: %s", e)


def save_feedback(request_id: str, rating: int, note: str | None) -> bool:
    # the log row is written after the answer is sent, so a very fast click can
    # arrive first: retry briefly before calling the id unknown
    for attempt in range(5):
        with pool().connection() as conn:
            cur = conn.execute("UPDATE query_log SET feedback=%s, feedback_note=%s WHERE request_id=%s",
                               (rating, note, request_id))
            if cur.rowcount == 1:
                return True
        time.sleep(0.3 * (attempt + 1))
    return False


def stats(course_id: str, days: int = 7) -> dict:
    with pool().connection() as conn:
        row = conn.execute(
            """SELECT count(*),
                      count(*) FILTER (WHERE cached),
                      count(*) FILTER (WHERE status = 'off_topic'),
                      count(*) FILTER (WHERE status = 'clarify'),
                      count(*) FILTER (WHERE retrieval_mode = 'keyword'),
                      count(*) FILTER (WHERE 'groq' = ANY(providers)),
                      count(*) FILTER (WHERE error IS NOT NULL),
                      percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms),
                      percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms),
                      count(*) FILTER (WHERE feedback = 1),
                      count(*) FILTER (WHERE feedback = -1)
               FROM query_log WHERE course_id = %s AND created_at > now() - make_interval(days => %s)""",
            (course_id, days),
        ).fetchone()
        langs = conn.execute(
            """SELECT language, count(*) FROM query_log WHERE course_id=%s AND created_at > now() - make_interval(days => %s)
               GROUP BY 1 ORDER BY 2 DESC""", (course_id, days)).fetchall()
    keys = ["questions", "cache_hits", "off_topic", "clarified", "degraded_keyword_only", "groq_failovers", "errors",
            "p50_latency_ms", "p95_latency_ms", "thumbs_up", "thumbs_down"]
    d = dict(zip(keys, row))
    d["languages"] = dict(langs)
    return d
