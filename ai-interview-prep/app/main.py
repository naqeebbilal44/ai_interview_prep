"""AI Interview Prep — FastAPI backend (role-based practice)."""

from __future__ import annotations

import random
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, llm, questions

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="AI Interview Prep", version="2.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def revalidate_assets(request, call_next):
    """Make browsers revalidate the page and static files after an update."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


class QuestionRequest(BaseModel):
    role: str = Field(min_length=1, max_length=80)
    role_id: Optional[str] = Field(default=None, max_length=60)
    difficulty: Optional[str] = Field(default=None, max_length=10)
    exclude: List[str] = Field(default_factory=list, max_length=40)


class EvaluateRequest(BaseModel):
    question_id: str = Field(min_length=1, max_length=120)
    answer: str = Field(min_length=1, max_length=20000)
    role: Optional[str] = Field(default=None, max_length=80)


class HelpRequest(BaseModel):
    answer: str = Field(default="", max_length=20000)
    role: Optional[str] = Field(default=None, max_length=80)


class ModelAnswerRequest(BaseModel):
    role: Optional[str] = Field(default=None, max_length=80)


def _find_question(question_id: str) -> Optional[Dict[str, Any]]:
    return questions.get_curated(question_id) or db.get_generated_question(question_id)


def _with_role(question: Dict[str, Any], role: str) -> Dict[str, Any]:
    enriched = dict(question)
    enriched["role"] = role
    enriched["focus"] = questions.focus_for(question)
    return enriched


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
async def health() -> dict:
    """Lightweight liveness probe for deployment platforms."""
    return {"status": "ok"}


@app.get("/api/config")
async def config() -> dict:
    provider = llm.provider_status()
    return {
        "provider": provider,
        "roles": questions.roles_payload(),
        "difficulties": questions.DIFFICULTIES,
        "session_lengths": [3, 5, 10],
        "default_session_length": 5,
        "generation": {
            "enabled": provider["provider"] != "mock",
            "batch_size": llm.GENERATION_BATCH_SIZE,
            "note": (
                "Questions are written for the role you enter with AI, with curated "
                "role-specific banks as a fallback."
            ),
        },
    }


@app.post("/api/question")
async def create_question(payload: QuestionRequest) -> dict:
    role = questions.normalize_role(payload.role)
    if not role:
        raise HTTPException(status_code=400, detail="Enter the role you are interviewing for.")

    difficulty = payload.difficulty if payload.difficulty in questions.DIFFICULTIES else None
    family = questions.family_for_role(role, payload.role_id)
    exclude = [item for item in payload.exclude if isinstance(item, str)][:30]

    provider = llm.active_provider()
    note = ""

    if provider != "mock":
        pool = db.generated_questions(role, difficulty)
        available = [q for q in pool if q["id"] not in exclude]
        if not available:
            try:
                recent = [a["title"] for a in db.list_attempts(12)] + [q["title"] for q in pool]
                batch = await llm.generate_questions(
                    role,
                    difficulty,
                    llm.GENERATION_BATCH_SIZE,
                    recent,
                )
                db.save_generated_questions(batch)
                available = [q for q in batch if q["id"] not in exclude] or batch
            except llm.LLMError as exc:
                note = "Could not generate a new question, so here is a curated one. " + str(exc)

        if available:
            chosen = _with_role(random.choice(available), role)
            return {"question": questions.public(chosen), "source": "ai", "note": note}

    chosen = questions.pick_curated(role, family, difficulty, exclude)
    if chosen is None:
        raise HTTPException(status_code=404, detail="No questions available for that role.")

    if not note and provider == "mock":
        note = (
            "Demo mode: using the curated role bank. Add an API key to generate fresh "
            "questions for any role."
        )

    return {"question": questions.public(chosen), "source": "curated", "note": note}


@app.get("/api/questions/{question_id}")
async def get_question(question_id: str) -> dict:
    question = _find_question(question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Question not found.")
    return {"question": questions.public(question)}


@app.get("/api/questions/{question_id}/hint")
async def hint(question_id: str, index: int = Query(default=0, ge=0)) -> dict:
    question = _find_question(question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Question not found.")
    hints = question.get("hints", [])
    if not hints:
        return {"hint": None, "index": 0, "total": 0}
    idx = min(index, len(hints) - 1)
    return {"hint": hints[idx], "index": idx, "total": len(hints)}


@app.post("/api/questions/{question_id}/help")
async def question_help(question_id: str, payload: HelpRequest) -> dict:
    """Coach the candidate when they are stuck, without revealing the model answer."""
    question = _find_question(question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Question not found.")

    role = questions.normalize_role(payload.role or "") or question.get("role") or "General"
    enriched = _with_role(question, role)
    result = await llm.help_candidate(enriched, payload.answer)

    return {
        "advice": result.advice,
        "provider": result.provider,
        "model": result.model,
        "degraded": result.degraded,
        "note": result.note,
    }


@app.post("/api/questions/{question_id}/model-answer")
async def question_model_answer(question_id: str, payload: ModelAnswerRequest) -> dict:
    """Return one strong sample answer when the candidate explicitly asks for it."""
    question = _find_question(question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Question not found.")

    role = questions.normalize_role(payload.role or "") or question.get("role") or "General"
    enriched = _with_role(question, role)
    result = await llm.write_model_answer(enriched)

    return {
        "answer": result.answer,
        "provider": result.provider,
        "model": result.model,
        "degraded": result.degraded,
        "note": result.note,
    }


@app.post("/api/evaluate")
async def evaluate(payload: EvaluateRequest) -> dict:
    question = _find_question(payload.question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Question not found.")

    answer = payload.answer.strip()
    if len(answer.split()) < 3:
        raise HTTPException(
            status_code=400,
            detail="Give a slightly longer answer — at least a sentence or two.",
        )

    role = questions.normalize_role(payload.role or "") or question.get("role") or "General"
    enriched = _with_role(question, role)

    result = await llm.evaluate(enriched, answer)
    attempt_id = db.save_attempt(enriched, answer, result.feedback, result.provider)

    return {
        "attempt_id": attempt_id,
        "question": questions.public(enriched),
        "feedback": result.feedback,
        "provider": result.provider,
        "model": result.model,
        "degraded": result.degraded,
        "note": result.note,
    }


@app.get("/api/history")
async def history(limit: int = Query(default=15, ge=1, le=50)) -> dict:
    return {"attempts": db.list_attempts(limit)}


@app.get("/api/attempts/{attempt_id}")
async def attempt(attempt_id: int) -> dict:
    item = db.get_attempt(attempt_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Attempt not found.")
    return {"attempt": item}


@app.delete("/api/history")
async def clear_history() -> dict:
    db.clear_history()
    return {"ok": True}


@app.get("/api/stats")
async def stats() -> dict:
    return db.stats()
