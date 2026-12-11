-- Postgres + pgvector schema (Neon / Supabase / local).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id            TEXT PRIMARY KEY,
    course_id     TEXT NOT NULL,          -- every query filters on this: no cross-course leakage
    source_type   TEXT NOT NULL CHECK (source_type IN ('video', 'pdf')),
    source_title  TEXT NOT NULL,
    lecture       TEXT,
    youtube_id    TEXT,
    start_sec     REAL,
    end_sec       REAL,
    page          INT,
    url           TEXT NOT NULL,
    text          TEXT NOT NULL,
    search_text   TEXT NOT NULL,
    content_hash  TEXT NOT NULL,          -- skip re-embedding unchanged chunks
    embedding     vector(768),
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_course_idx ON chunks (course_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

-- Observability: one row per answered question, plus student feedback.
CREATE TABLE IF NOT EXISTS query_log (
    request_id      TEXT PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    course_id       TEXT NOT NULL,
    client_hash     TEXT,                 -- salted hash, never the raw IP
    question        TEXT NOT NULL,
    language        TEXT,
    search_query    TEXT,
    retrieval_mode  TEXT,                 -- hybrid | keyword (degraded)
    providers       TEXT[],               -- e.g. {gemini,groq} shows failovers
    answerable      BOOLEAN,
    cached          BOOLEAN NOT NULL DEFAULT false,
    latency_ms      INT,
    retrieved_ids   TEXT[],
    cited_ids       TEXT[],
    error           TEXT,
    feedback        SMALLINT CHECK (feedback IN (-1, 1)),
    feedback_note   TEXT
);
CREATE INDEX IF NOT EXISTS query_log_created_idx ON query_log (created_at);

ALTER TABLE query_log ADD COLUMN IF NOT EXISTS status TEXT;  -- answered | clarify | off_topic
