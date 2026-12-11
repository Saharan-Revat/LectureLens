"""Load chunks.jsonl into Postgres, then embed any rows still missing a vector.

Run:  uv run python scripts/load_db.py      (needs GEMINI_API_KEY and DATABASE_URL in .env)

Two phases so the app is usable before embedding finishes:
1. upsert all chunk text (keyword search works immediately)
2. embed rows with NULL embedding in batches, committing each batch, so a quota
   error or crash keeps all progress; just rerun later.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import psycopg  # noqa: E402
from pgvector.psycopg import register_vector  # noqa: E402

from lecturelens.embeddings import cached_vectors, content_hash, embed_documents  # noqa: E402

COLS = ["id", "course_id", "source_type", "source_title", "lecture", "youtube_id",
        "start_sec", "end_sec", "page", "url", "text", "search_text"]
BATCH = 50


def main():
    rows = [json.loads(l) for l in open("data/processed/chunks.jsonl")]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(open("lecturelens/db/schema.sql").read())
        register_vector(conn)
        with conn.cursor() as cur:
            for r in rows:
                h = content_hash(r["search_text"])
                cur.execute(
                    f"INSERT INTO chunks ({', '.join(COLS)}, content_hash) "
                    f"VALUES ({', '.join(['%s'] * (len(COLS) + 1))}) "
                    "ON CONFLICT (id) DO UPDATE SET text=EXCLUDED.text, search_text=EXCLUDED.search_text, "
                    "url=EXCLUDED.url, content_hash=EXCLUDED.content_hash, "
                    # text changed -> old vector is stale
                    "embedding = CASE WHEN chunks.content_hash = EXCLUDED.content_hash "
                    "THEN chunks.embedding ELSE NULL END",
                    [r[c] for c in COLS] + [h],
                )
            # chunks no longer produced by ingestion (e.g. filtered boilerplate) must go
            for course in {r["course_id"] for r in rows}:
                keep = [r["id"] for r in rows if r["course_id"] == course]
                cur.execute("DELETE FROM chunks WHERE course_id = %s AND NOT (id = ANY(%s))", (course, keep))
                print(f"deleted {cur.rowcount} stale chunks from {course}")
        conn.commit()
        print(f"upserted {len(rows)} chunks")

        todo = conn.execute("SELECT id, search_text FROM chunks WHERE embedding IS NULL ORDER BY id").fetchall()
        # free wins first: anything already in the local cache costs no quota
        with conn.cursor() as cur:
            for (cid, _), v in zip(todo, cached_vectors([t for _, t in todo])):
                if v is not None:
                    cur.execute("UPDATE chunks SET embedding = %s WHERE id = %s", (np.array(v), cid))
        conn.commit()
        todo = conn.execute("SELECT id, search_text FROM chunks WHERE embedding IS NULL ORDER BY id").fetchall()
        print(f"{len(todo)} chunks need embeddings")
        for s in range(0, len(todo), BATCH):
            batch = todo[s : s + BATCH]
            vecs = embed_documents([t for _, t in batch])
            with conn.cursor() as cur:
                for (cid, _), v in zip(batch, vecs):
                    cur.execute("UPDATE chunks SET embedding = %s WHERE id = %s", (np.array(v), cid))
            conn.commit()
        print("done: all chunks embedded")


if __name__ == "__main__":
    main()
