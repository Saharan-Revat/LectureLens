# LectureLens

**A multilingual AI teaching assistant for recorded online courses. Every answer cites the exact lecture moment or PDF page it came from.**

### 🔗 Live demo: **[lecture-lens-delta.vercel.app](https://lecture-lens-delta.vercel.app)**

> Demo course: MIT 18.06 Linear Algebra (Gilbert Strang): 35 video lectures plus problem sets, exams and notes.
> The API runs on a free plan that sleeps when idle, so the first question may take ~30–60 s.

Online students rewatch hour-long lectures to find a two-minute explanation, often in their second language. LectureLens answers their question in the language they asked in, grounded only in the course's own material, and jumps the video to the moment the professor explains it.

---

## What it does

| | |
|---|---|
| 🎯 **Cited, clickable answers** | Every claim cites a source. Video citations seek the embedded player to the exact timestamp; PDF citations open the exact page. |
| 🌍 **Ask in any language** | Hindi, Spanish and other languages get answers in the same language, with key terms also given in English (*"espacio nulo (null space)"*) so they still match the lectures and exams. |
| 🧭 **Understands where you are** | "In lecture 24 at 27:00, what is ucal?" pins that moment of that lecture. Follow-ups like "why does *it* have eigenvalue 1?" resolve from the conversation. |
| 🙋 **Asks back instead of guessing** | If the answer isn't found, it asks which lecture you mean and offers clickable lecture choices (the ones it just cited, plus the best matches). Off-topic questions (tuition dates, "ignore your rules…") get a clear refusal. |
| ➗ **Math that renders** | LaTeX rendered with KaTeX; math in PDFs extracted correctly (see below). |
| 👍 **Feedback and metrics** | Thumbs up/down per answer; `/stats` reports p50/p95 latency, cache hits, provider failovers, clarifications and languages. |

---

## Architecture

```mermaid
flowchart LR
    U[Student<br/>Next.js on Vercel] -->|question + recent turns<br/>+ cited lectures| API[FastAPI on Render]
    API --> G{Guards<br/>rate limit · input limits · cache}
    G --> RW[Rewrite<br/>language · follow-ups ·<br/>lecture & timestamp]
    RW --> R[Hybrid retrieval]
    R --> PG[(Neon Postgres<br/>pgvector + full-text)]
    R --> A[Grounded answer<br/>answered · clarify · off_topic]
    A --> LLM1[Gemini]
    A -.failover.-> LLM2[Groq]
    API --> LOG[(query_log + feedback)]
```

**Ingestion (offline):** OCW captions (WebVTT) → ~220-word timestamped chunks with overlap · TeX PDFs → math-aware page chunks → Gemini embeddings (768-d) → Postgres/pgvector. **1,348 chunks** (1,068 video, 280 PDF).

**Stack:** Python · FastAPI · Postgres + pgvector (Neon) · Gemini (answers + multilingual embeddings) · Groq (fallback LLM) · Next.js + Tailwind + KaTeX · Render + Vercel. **Total running cost: $0.**

---

## Evaluation

A 32-question retrieval benchmark ([`eval/questions.jsonl`](eval/questions.jsonl)): concept questions, symbolic math (`A^T A`), a PDF-only question, Hindi and Spanish questions, and off-topic controls. A hit means a chunk from the correct lecture or document is in the top 5.

| Retrieval method | Hit@5 | MRR@10 | English / Multilingual Hit@5 |
|---|---|---|---|
| Keyword (BM25) baseline | 0.73 | 0.46 | 0.85 / **0.00** |
| Dense (Gemini embeddings) | **1.00** | **0.95** | 1.00 / 1.00 |
| Hybrid, equal-weight RRF | 0.97 | 0.75 | 0.96 / 1.00 |
| **Hybrid, keyword weight 0.25 (shipped)** | **1.00** | 0.89 | 1.00 / 1.00 |

**Decision driven by data:** the textbook move is equal-weight hybrid search, but here it *lowered* MRR from 0.95 to 0.75. Keyword weight 0.25 keeps a 100% hit rate while still catching exact-term lookups like "Problem 23" that embeddings can miss.

Reproduce: `uv run python scripts/eval_retrieval.py --dense`

---

## Production problems found and fixed

Building the happy path took a day. Most of the work was in what broke once real questions, real quotas and real infrastructure were involved.

| Problem (how it showed up) | Root cause | Fix |
|---|---|---|
| **PDF math was garbled:** `‖v‖` came out as `kvk`, and dot products were on the wrong line | TeX's math font (CMSY) maps glyphs to the wrong Unicode; PDF stream order ≠ visual order | Font-aware glyph repair, then rebuild lines from span bounding boxes sorted by position ([`pdfs.py`](lecturelens/ingest/pdfs.py)) |
| **Spoken vs. written math:** lectures say "A transpose A", notes write `AᵀA`, students type `A^T A` | Three surface forms of the same idea | Canonicalize to one form for queries and chunks, plus spoken-word aliases for symbols in the search index ([`math_text.py`](lecturelens/ingest/math_text.py)) |
| **Hindi/Spanish questions retrieved nothing** (0% for keyword search) | Course and full-text index are English | A fast LLM rewrites each question into an English search query; the answer comes back in the student's language |
| **Free-tier embedding quota (1,000/day) ran out mid-ingestion** | Quota counts per text, not per request | Content-hash disk cache, two-phase loading (text first, so keyword search works immediately; vectors fill in later, committed per batch), and fail-fast on daily-quota errors instead of minutes of pointless retries |
| **Embedding API down → whole bot down** | Hard dependency on one API | Graceful degradation to keyword-only search, flagged in the UI and logs; degraded answers aren't cached |
| **Gemini rate-limited or erroring** | Single LLM provider | Automatic failover to Groq; quota errors skip retries and fail over immediately (tested by forcing Gemini failures) |
| **Math-heavy answers failed and silently went to the fallback model** | LaTeX backslashes (`\lambda`) produced invalid JSON from the model | Answers use a plain-text status header + body instead of JSON |
| **Citations like `[4, 6]` weren't clickable**, and fake numbers like `[9]` could appear | Model formatting varies; models can cite excerpts that don't exist | Normalize grouped citations; strip citations to nonexistent excerpts; an "answer" with zero valid citations is not treated as grounded |
| **Groq math rendered as raw `\( … \)`** | Providers use different LaTeX delimiters | Normalize to `$…$` / `$$…$$` before rendering |
| **"The assistant is temporarily unavailable" after idle time** | Neon (serverless Postgres) closes idle connections; the pool handed out a dead one | Pool health checks, idle recycling, TCP keepalives, retry once on a dropped connection; verified by killing a live DB connection mid-session |
| **Every "about this lecture" question cited "MIT OpenCourseWare… Terms of Use"** | A citation footer page in every OCW PDF made 23 junk chunks | Strip boilerplate at ingestion; the loader now deletes chunks that ingestion no longer produces |
| **"In lecture 24 at 27:00, what is ucal?" → "not in the course"** | Lecture/time treated as plain words; no conversation memory; "Ucal" is written on the board but spoken as "u Cal" | Extract lecture + timestamp and pin that caption chunk; send recent turns to resolve follow-ups; boost lectures cited in the previous answer |
| **Flat "not found" replies were a dead end** | Binary answer/refuse design | A third status, *clarify*, offers clickable lecture choices; a failed choice says so and suggests others instead of repeating itself |
| **👍 clicked instantly returned "unknown request"** | Feedback raced the background log write | Short bounded retry before reporting an unknown id |
| **Video autoplayed on every answer** | UX: the answer auto-opened the citation | Answers cue the video paused; it plays only on a click |

Other production details: per-client token-bucket rate limiting, 500-character input cap, LRU + TTL answer cache (repeat question: ~6 s → ~1 ms), per-course filtering on every query (no cross-course leakage), excerpts passed as data not instructions (prompt-injection attempts refused), IPs stored only as salted hashes, and a request id on every response for tracing.

---

## Run it locally

```bash
cp .env.example .env            # GEMINI_API_KEY, GROQ_API_KEY, DATABASE_URL (free tiers)
uv sync
uv run python scripts/build_chunks.py   # needs the OCW course zip unpacked in data/raw/ocw
uv run python scripts/load_db.py        # idempotent; rerun to resume after a quota reset
uv run uvicorn lecturelens.api:app --port 8000

cd web && cp .env.example .env.local && npm install && npm run dev   # http://localhost:3000
```

**Repo map:** [`lecturelens/ingest/`](lecturelens/ingest) captions and PDF parsing · [`retrieval.py`](lecturelens/retrieval.py) hybrid search · [`rag.py`](lecturelens/rag.py) rewrite, answer, clarify · [`llm.py`](lecturelens/llm.py) provider failover · [`guards.py`](lecturelens/guards.py) cache and rate limit · [`observability.py`](lecturelens/observability.py) logging and stats · [`web/`](web) Next.js UI · [`eval/`](eval) benchmark

---

## Roadmap

- **Streaming answers:** median latency is ~8 s end to end; streaming tokens would make it feel instant.
- **Answer-quality eval:** faithfulness and citation accuracy, not just retrieval.
- **Board OCR:** read notation written on the chalkboard from video frames, so "Ucal" matches without context.
- **Live Zoom sessions:** ingest recorded class meetings the same way as lectures.
- **Shared cache and rate limits (Redis)** for multiple API instances; GraphRAG over course concepts; recommended external videos.

---

*Course content © MIT OpenCourseWare, licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a non-commercial portfolio project.*
