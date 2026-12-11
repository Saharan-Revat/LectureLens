"""FastAPI app.

Run locally:  uv run uvicorn lecturelens.api:app --reload
"""

import logging
import os
import uuid
from typing import Literal

from dotenv import load_dotenv

load_dotenv(".env")

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from . import observability as obs  # noqa: E402
from . import rag  # noqa: E402
from .guards import RateLimiter, TTLCache  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("lecturelens")

COURSES = {"mit-18.06-s10"}
MAX_QUESTION_CHARS = 500

app = FastAPI(title="LectureLens")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["GET", "POST"], allow_headers=["*"],
)
cache = TTLCache()
limiter = RateLimiter(per_min=int(os.getenv("RATE_PER_MIN", "10")), burst=int(os.getenv("RATE_BURST", "5")))


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=MAX_QUESTION_CHARS)
    course_id: str = "mit-18.06-s10"
    history: list[Turn] = Field(default_factory=list, max_length=6)  # recent turns, for follow-ups
    context_lectures: list[str] = Field(default_factory=list, max_length=5)  # cited in last answer
    focus_lecture: str | None = Field(default=None, max_length=4)  # picked from a clarification

    @field_validator("question")
    @classmethod
    def strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 2:
            raise ValueError("question is empty")
        return v


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=6, max_length=40)
    rating: int = Field(ge=-1, le=1)
    note: str | None = Field(default=None, max_length=1000)


def client_id(req: Request) -> str:
    # behind Render's proxy the real client IP is the first X-Forwarded-For entry
    fwd = req.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (req.client.host if req.client else "unknown")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/chat")
def chat(body: ChatRequest, request: Request, bg: BackgroundTasks):
    rid = uuid.uuid4().hex[:12]
    client = client_id(request)
    if body.course_id not in COURSES:
        raise HTTPException(404, "unknown course")

    ok, retry = limiter.allow(client)
    if not ok:
        return JSONResponse({"error": "Too many questions, please wait a moment.", "retry_after_s": retry},
                            status_code=429, headers={"Retry-After": str(retry)})

    # only context-free questions are cacheable: with history the same words can mean different things
    stateless = not (body.history or body.context_lectures or body.focus_lecture)
    key = cache.key(body.course_id, body.question)
    if stateless and (hit := cache.get(key)) is not None:
        log.info("rid=%s cache=hit", rid)
        bg.add_task(obs.log_query, rid, body.course_id, client, body.question, hit, True)
        return {**hit, "request_id": rid, "cached": True}

    try:
        ans = rag.answer(body.question, body.course_id,
                         history=[t.model_dump() for t in body.history],
                         context_lectures=body.context_lectures, focus_lecture=body.focus_lecture)
    except Exception:
        log.exception("rid=%s answer failed", rid)
        bg.add_task(obs.log_query, rid, body.course_id, client, body.question, None, False, "answer_failed")
        return JSONResponse({"error": "The assistant is temporarily unavailable. Please try again shortly.",
                             "request_id": rid}, status_code=503)

    out = ans.to_dict()
    log.info("rid=%s lang=%s status=%s mode=%s providers=%s latency_ms=%s",
             rid, ans.language, ans.status, ans.meta.get("retrieval_mode"),
             ans.meta.get("providers"), ans.meta.get("latency_ms"))
    if stateless and ans.meta.get("retrieval_mode") == "hybrid":  # don't cache degraded answers
        cache.set(key, out)
    bg.add_task(obs.log_query, rid, body.course_id, client, body.question, out, False)
    return {**out, "request_id": rid, "cached": False}


@app.post("/feedback")
def feedback(body: FeedbackRequest):
    if body.rating == 0:
        raise HTTPException(422, "rating must be 1 or -1")
    if not obs.save_feedback(body.request_id, body.rating, body.note):
        raise HTTPException(404, "unknown request_id")
    return {"ok": True}


@app.get("/stats")
def stats(course_id: str = "mit-18.06-s10", days: int = 7):
    return obs.stats(course_id, max(1, min(days, 90)))
