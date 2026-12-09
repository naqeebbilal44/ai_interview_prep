"""LLM provider abstraction with a deterministic offline fallback."""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

SYSTEM_PROMPT = (
    "You are a senior interviewer and coach at a top tech company. "
    "You evaluate a candidate's practice answer to an interview question for their target role. "
    "Be direct, specific, and encouraging. Judge the answer, never the person. Assume the candidate "
    "is preparing for real interviews. Never invent facts about the candidate. "
    "Return ONLY a single valid JSON object with the exact schema requested. "
    "No markdown fences and no commentary outside the JSON."
)

QUESTION_SYSTEM_PROMPT = (
    "You are a hiring manager who writes realistic interview questions for roles at strong tech "
    "companies. You know what candidates are actually asked: a mix of hands-on technical work, "
    "system and product design, debugging, domain judgment, and behavioral questions. "
    "Questions must be answerable in a spoken interview without a live coding environment. "
    "Return ONLY a single valid JSON object with the exact schema requested. "
    "No markdown fences and no commentary outside the JSON."
)

HELP_SYSTEM_PROMPT = (
    "You are a supportive interview coach. A candidate is stuck on a practice question and asks for "
    "help. Explain how to think about the problem and how to structure a strong answer. Do NOT give "
    "the full answer, do not write their response for them, and do not simply list the rubric. Be "
    "concrete and encouraging. Return ONLY a single valid JSON object with the exact schema "
    "requested. No markdown fences and no commentary outside the JSON."
)

MODEL_ANSWER_SYSTEM_PROMPT = (
    "You are a senior interviewer and coach at a top tech company. Write a strong, realistic sample "
    "answer that a candidate could give out loud in an interview. Use first person, be specific to "
    "the role and question, cover the rubric points, and include at least one trade-off or failure "
    "mode. Do not mention the rubric or that this is a sample. Return ONLY a single valid JSON "
    "object with the exact schema requested. No markdown fences and no commentary outside the JSON."
)

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

REQUEST_TIMEOUT = httpx.Timeout(90.0, connect=15.0)


class LLMError(RuntimeError):
    pass


@dataclass
class Evaluation:
    feedback: Dict[str, Any]
    provider: str
    model: str
    degraded: bool = False
    note: str = ""


@dataclass
class Help:
    advice: Dict[str, Any]
    provider: str
    model: str
    degraded: bool = False
    note: str = ""


@dataclass
class ModelAnswer:
    answer: str
    provider: str
    model: str
    degraded: bool = False
    note: str = ""


# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------

def active_provider() -> str:
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit in {"openai", "anthropic", "groq", "mock"}:
        return explicit
    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "anthropic"
    return "mock"


def active_model(provider: str) -> str:
    if provider == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    if provider == "anthropic":
        return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
    if provider == "groq":
        return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
    return "heuristic"


def provider_status() -> Dict[str, Any]:
    provider = active_provider()
    model = active_model(provider)
    if provider == "mock":
        reason = "No API key configured — running the offline heuristic coach."
    else:
        reason = ""
    return {
        "provider": provider,
        "model": model,
        "demo": provider == "mock",
        "note": reason,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def evaluate(question: Dict[str, Any], answer: str) -> Evaluation:
    provider = active_provider()
    model = active_model(provider)

    if provider == "mock":
        return Evaluation(feedback=mock_feedback(question, answer), provider="mock", model="heuristic")

    prompt = build_user_prompt(question, answer)
    try:
        raw_text = await _call_provider(provider, model, prompt)
        raw = _extract_json(raw_text)
        feedback = _normalize(raw, question, answer)
        return Evaluation(feedback=feedback, provider=provider, model=model)
    except LLMError as exc:
        # Never leave the candidate stranded: fall back to the local coach.
        return Evaluation(
            feedback=mock_feedback(question, answer),
            provider="mock",
            model="heuristic",
            degraded=True,
            note=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - defensive fallback
        return Evaluation(
            feedback=mock_feedback(question, answer),
            provider="mock",
            model="heuristic",
            degraded=True,
            note="Unexpected error talking to the AI provider: %s" % exc,
        )


def build_user_prompt(question: Dict[str, Any], answer: str) -> str:
    criteria = "\n".join("- " + c for c in question.get("criteria", []))
    context = " · ".join(
        str(value)
        for value in (
            question.get("role"),
            question.get("focus") or question.get("category"),
            question.get("difficulty"),
        )
        if value
    )
    return (
        "QUESTION (%s): %s\n\n%s\n\n"
        "WHAT A STRONG ANSWER SHOULD COVER (internal rubric):\n%s\n\n"
        "CANDIDATE ANSWER:\n\"\"\"\n%s\n\"\"\"\n\n"
        "Evaluate the answer against the rubric. Return JSON with exactly these keys:\n"
        "{\n"
        '  "overall_score": integer from 0 to 10 (5 = average, 8 = strong),\n'
        '  "verdict": "short hire-signal label, 3-5 words",\n'
        '  "summary": "2-3 sentence assessment",\n'
        '  "strengths": ["3 specific strengths tied to this answer"],\n'
        '  "gaps": ["2-4 specific gaps, mistakes, or missing points"],\n'
        '  "model_answer": "a concise, strong model answer in markdown, 150-250 words",\n'
        '  "follow_up_questions": ["2-3 probing follow-ups an interviewer would ask"],\n'
        '  "next_steps": ["2-3 concrete things to practice next"]\n'
        "}\n"
        "Be calibrated: do not inflate scores. If the answer is empty or off-topic, score 0-2."
    ) % (context, question.get("title", ""), question.get("prompt", ""), criteria, answer)


# ---------------------------------------------------------------------------
# Question generation
# ---------------------------------------------------------------------------

GENERATION_BATCH_SIZE = 4


def build_generation_prompt(
    role: str,
    difficulty: Optional[str],
    count: int,
    exclude_titles: Optional[List[str]] = None,
) -> str:
    example = ", ".join((exclude_titles or [])[:15]) or "none"
    level = difficulty if difficulty in {"easy", "medium", "hard"} else "mixed"
    return (
        "ROLE: %s\n"
        "DIFFICULTY: %s\n\n"
        "Write %d distinct interview questions that a candidate for this role would realistically "
        "be asked. The questions should test what this role actually does day to day, not generic "
        "trivia. When writing more than one question, mix the types: at least one hands-on technical "
        "or debugging question, one design/scenario question, and one behavioral or role-judgment "
        "question. Each question should be answerable out loud in 2-4 minutes, without a live coding "
        "environment (algorithm questions can be explained verbally).\n\n"
        "Do not repeat these recently used questions: %s\n\n"
        "Return JSON with exactly this shape:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "title": "short, specific question title",\n'
        '      "focus": "short skill area, e.g. \'RAG systems\', \'SQL\', \'Incident response\'",\n'
        '      "difficulty": "easy | medium | hard",\n'
        '      "prompt": "the full question as you would ask it, including the scenario",\n'
        '      "tags": ["3-5 short topic tags"],\n'
        '      "hints": ["3 progressive hints that help without giving away the answer"],\n'
        '      "criteria": ["4-6 concrete points a strong answer should cover"]\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Keep titles concrete and avoid duplicates. Vary focus areas across the set."
    ) % (role, level, count, example)


async def generate_questions(
    role: str,
    difficulty: Optional[str],
    count: int = GENERATION_BATCH_SIZE,
    exclude_titles: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Ask the active LLM to write role-specific questions with rubrics."""
    provider = active_provider()
    if provider == "mock":
        raise LLMError("No AI provider is configured for question generation.")

    model = active_model(provider)
    prompt = build_generation_prompt(role, difficulty, count, exclude_titles)
    raw_text = await _call_provider(
        provider,
        model,
        prompt,
        system_prompt=QUESTION_SYSTEM_PROMPT,
        max_tokens=3200,
    )
    raw = _extract_json(raw_text)
    items = _normalize_generated(raw, role, difficulty, count)
    if not items:
        raise LLMError("The AI did not return usable questions.")
    return items


def _normalize_generated(
    raw: Any,
    role: str,
    difficulty: Optional[str],
    count: int = GENERATION_BATCH_SIZE,
) -> List[Dict[str, Any]]:
    items = raw.get("questions") if isinstance(raw, dict) else raw
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return []

    default_difficulty = difficulty if difficulty in {"easy", "medium", "hard"} else "medium"
    output: List[Dict[str, Any]] = []
    seen_titles = set()

    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        prompt = str(item.get("prompt", "")).strip()
        criteria = _string_list(item.get("criteria"), 6)
        if not title or not prompt or len(criteria) < 2:
            continue
        key = title.lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)

        level = str(item.get("difficulty", "")).strip().lower()
        if level not in {"easy", "medium", "hard"}:
            level = default_difficulty
        focus = str(item.get("focus", "")).strip() or "General"

        output.append(
            {
                "id": "gen_" + uuid.uuid4().hex[:12],
                "role": role,
                "focus": focus[:60],
                "difficulty": level,
                "title": title[:160],
                "prompt": prompt,
                "tags": _string_list(item.get("tags"), 6),
                "hints": _string_list(item.get("hints"), 4),
                "criteria": criteria,
                "source": "ai",
            }
        )
        if len(output) >= count:
            break

    return output


# ---------------------------------------------------------------------------
# Coaching help ("I'm stuck")
# ---------------------------------------------------------------------------

def build_help_prompt(question: Dict[str, Any], partial_answer: str = "") -> str:
    criteria = "\n".join("- " + c for c in question.get("criteria", []))
    context = " · ".join(
        str(value)
        for value in (
            question.get("role"),
            question.get("focus") or question.get("category"),
            question.get("difficulty"),
        )
        if value
    )
    partial = (partial_answer or "").strip() or "(nothing written yet)"
    return (
        "CONTEXT: %s\n\n"
        "QUESTION: %s\n\n%s\n\n"
        "WHAT A STRONG ANSWER SHOULD COVER (internal rubric — do not list these verbatim):\n%s\n\n"
        "CANDIDATE'S PARTIAL ANSWER (may be empty):\n\"\"\"\n%s\n\"\"\"\n\n"
        "The candidate is stuck. Coach them on how to think about this specific question: what to "
        "clarify, how to structure a strong answer, and what good looks like. Do NOT give the full "
        "answer, do not write their response for them, and do not dump the rubric as a list. Be "
        "concrete and encouraging. Return JSON with exactly these keys:\n"
        "{\n"
        '  "encouragement": "one short, specific encouraging sentence",\n'
        '  "approach": ["4-5 short bullets on how to break down and structure a strong answer"],\n'
        '  "next_step": "one concrete thing to do in the next 60 seconds"\n'
        "}"
    ) % (context, question.get("title", ""), question.get("prompt", ""), criteria, partial)


async def help_candidate(
    question: Dict[str, Any],
    partial_answer: str = "",
) -> Help:
    """Give structured coaching when the candidate is stuck, without the answer."""
    provider = active_provider()
    model = active_model(provider)

    if provider == "mock":
        return Help(advice=mock_help(question), provider="mock", model="heuristic")

    prompt = build_help_prompt(question, partial_answer)
    try:
        raw_text = await _call_provider(
            provider,
            model,
            prompt,
            system_prompt=HELP_SYSTEM_PROMPT,
            max_tokens=900,
        )
        raw = _extract_json(raw_text)
        return Help(advice=_normalize_help(raw, question), provider=provider, model=model)
    except LLMError as exc:
        return Help(
            advice=mock_help(question),
            provider="mock",
            model="heuristic",
            degraded=True,
            note=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - defensive fallback
        return Help(
            advice=mock_help(question),
            provider="mock",
            model="heuristic",
            degraded=True,
            note="Unexpected error talking to the AI provider: %s" % exc,
        )


def _normalize_help(raw: Dict[str, Any], question: Dict[str, Any]) -> Dict[str, Any]:
    fallback = mock_help(question)
    approach = _string_list(raw.get("approach"), 6) or _string_list(raw.get("guidance"), 6)
    next_step = raw.get("next_step", raw.get("nextStep", ""))
    encouragement = raw.get("encouragement", "")
    return {
        "encouragement": (
            encouragement.strip() if isinstance(encouragement, str) and encouragement.strip()
            else fallback["encouragement"]
        ),
        "approach": approach or fallback["approach"],
        "next_step": (
            next_step.strip() if isinstance(next_step, str) and next_step.strip()
            else fallback["next_step"]
        ),
    }


# ---------------------------------------------------------------------------
# Optional model answer ("show me one strong answer")
# ---------------------------------------------------------------------------

def build_model_answer_prompt(question: Dict[str, Any]) -> str:
    criteria = "\n".join("- " + c for c in question.get("criteria", []))
    context = " · ".join(
        str(value)
        for value in (
            question.get("role"),
            question.get("focus") or question.get("category"),
            question.get("difficulty"),
        )
        if value
    )
    return (
        "CONTEXT: %s\n\n"
        "QUESTION: %s\n\n%s\n\n"
        "WHAT A STRONG ANSWER SHOULD COVER (internal rubric):\n%s\n\n"
        "Write a strong sample answer for this question as the candidate would say it in a real "
        "interview. Use first person, sound natural and specific, and cover the important rubric "
        "points. Include at least one trade-off, constraint, or failure mode. Aim for 150-250 words. "
        "Do not mention the rubric or that this is a sample answer. Return JSON with exactly this "
        "key:\n"
        '  "answer": "the full sample answer"'
    ) % (context, question.get("title", ""), question.get("prompt", ""), criteria)


async def write_model_answer(question: Dict[str, Any]) -> ModelAnswer:
    """Write one strong sample answer, revealed only when the candidate asks for it."""
    provider = active_provider()
    model = active_model(provider)

    if provider == "mock":
        return ModelAnswer(
            answer=mock_feedback(question, "")["model_answer"],
            provider="mock",
            model="heuristic",
        )

    prompt = build_model_answer_prompt(question)
    try:
        raw_text = await _call_provider(
            provider,
            model,
            prompt,
            system_prompt=MODEL_ANSWER_SYSTEM_PROMPT,
            max_tokens=900,
        )
        raw = _extract_json(raw_text)
        answer = raw.get("answer", raw.get("model_answer", raw.get("modelAnswer", "")))
        if not isinstance(answer, str) or not answer.strip():
            raise LLMError("The AI returned an empty model answer.")
        return ModelAnswer(answer=answer.strip(), provider=provider, model=model)
    except LLMError as exc:
        return ModelAnswer(
            answer=mock_feedback(question, "")["model_answer"],
            provider="mock",
            model="heuristic",
            degraded=True,
            note=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - defensive fallback
        return ModelAnswer(
            answer=mock_feedback(question, "")["model_answer"],
            provider="mock",
            model="heuristic",
            degraded=True,
            note="Unexpected error talking to the AI provider: %s" % exc,
        )


def mock_help(question: Dict[str, Any]) -> Dict[str, Any]:
    focus = str(question.get("focus") or question.get("category") or "the core problem")
    hints = question.get("hints") or []
    approach = [
        "Restate the question in your own words and name the goal for %s before you dive in." % focus,
        "State your assumptions and the constraints that matter — scale, latency, users, or safety.",
        "Give a high-level approach first, then one concrete example or walkthrough.",
        "Call out at least one trade-off and the most likely failure mode.",
        "Finish with how you would test, monitor, or measure success.",
    ]
    if hints:
        approach.insert(1, "A nudge: " + str(hints[0]))
    return {
        "encouragement": (
            "Take a breath — interviewers care more about how you reason than about a perfect answer."
        ),
        "approach": approach[:5],
        "next_step": (
            "Write a 3-line outline (goal, approach, trade-off), then turn each line into a sentence."
        ),
    }


# ---------------------------------------------------------------------------
# HTTP calls
# ---------------------------------------------------------------------------

async def _call_provider(
    provider: str,
    model: str,
    prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    max_tokens: int = 1400,
) -> str:
    if provider == "openai":
        return await _call_openai(model, prompt, system_prompt, max_tokens)
    if provider == "anthropic":
        return await _call_anthropic(model, prompt, system_prompt, max_tokens)
    if provider == "groq":
        return await _call_groq(model, prompt, system_prompt, max_tokens)
    raise LLMError("Unknown provider: %s" % provider)


async def _call_openai(model: str, prompt: str, system_prompt: str, max_tokens: int) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise LLMError("OPENAI_API_KEY is not set.")
    return await _call_openai_compatible(
        OPENAI_URL,
        api_key,
        "OpenAI",
        model,
        prompt,
        system_prompt,
        max_tokens,
        json_mode=True,
    )


async def _call_groq(model: str, prompt: str, system_prompt: str, max_tokens: int) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set.")
    # Groq is OpenAI-compatible. JSON mode is not supported by every Groq model,
    # so rely on the strict prompts and robust JSON extraction instead.
    return await _call_openai_compatible(
        GROQ_URL,
        api_key,
        "Groq",
        model,
        prompt,
        system_prompt,
        max_tokens,
        json_mode=False,
    )


async def _call_openai_compatible(
    url: str,
    api_key: str,
    label: str,
    model: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    json_mode: bool = False,
) -> str:
    headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        resp = await client.post(url, headers=headers, json=body)
    if resp.status_code >= 400:
        raise LLMError("%s returned %s: %s" % (label, resp.status_code, _short(resp.text)))
    try:
        data = resp.json()
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMError("Unexpected %s response shape: %s" % (label, exc))


async def _call_anthropic(model: str, prompt: str, system_prompt: str, max_tokens: int) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise LLMError("ANTHROPIC_API_KEY is not set.")

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.4,
        "system": system_prompt,
        "messages": [{"role": "user", "content": prompt}],
    }
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        resp = await client.post(ANTHROPIC_URL, headers=headers, json=body)
    if resp.status_code >= 400:
        raise LLMError("Anthropic returned %s: %s" % (resp.status_code, _short(resp.text)))
    try:
        data = resp.json()
        parts = [block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"]
        return "\n".join(parts).strip()
    except (KeyError, ValueError) as exc:
        raise LLMError("Unexpected Anthropic response shape: %s" % exc)


def _short(text: str, limit: int = 300) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")


# ---------------------------------------------------------------------------
# Parsing and normalization
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> Dict[str, Any]:
    if not text or not text.strip():
        raise LLMError("The AI provider returned an empty response.")

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass

    raise LLMError("Could not parse the AI response as JSON.")


def _string_list(value: Any, limit: int = 5) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [line.strip(" -•\t") for line in value.splitlines() if line.strip()]
        return [p for p in parts if p][:limit]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, (int, float)):
                out.append(str(item))
        return out[:limit]
    return [str(value)]


def _score(value: Any) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 5.0
    return int(max(0, min(10, round(number))))


def _verdict(score: int, raw: Any) -> str:
    if isinstance(raw, str):
        label = raw.strip()
        if label:
            return label[:60]
    if score >= 8:
        return "Strong hire signal"
    if score >= 6:
        return "Promising, needs polish"
    if score >= 4:
        return "Developing"
    return "Needs significant work"


def _normalize(raw: Dict[str, Any], question: Dict[str, Any], answer: str) -> Dict[str, Any]:
    score = _score(raw.get("overall_score", raw.get("score", 5)))
    criteria = question.get("criteria", [])

    model_answer = raw.get("model_answer", raw.get("modelAnswer", ""))
    if not isinstance(model_answer, str) or not model_answer.strip():
        bullets = "\n".join("- " + c for c in criteria)
        model_answer = "A strong answer would cover:\n" + bullets

    strengths = _string_list(raw.get("strengths"), 5)
    gaps = _string_list(raw.get("gaps"), 5)
    follow_ups = _string_list(raw.get("follow_up_questions", raw.get("followUps")), 4)
    next_steps = _string_list(raw.get("next_steps", raw.get("nextSteps")), 4)

    if not strengths:
        strengths = ["You produced a complete answer worth reviewing."]
    if not gaps:
        gaps = ["Add more depth on trade-offs and edge cases."]
    if not follow_ups:
        follow_ups = ["How would your approach change at 10x the scale?"]
    if not next_steps:
        next_steps = ["Re-answer this question aloud in under three minutes."]

    summary = raw.get("summary", "")
    if not isinstance(summary, str):
        summary = str(summary)

    return {
        "overall_score": score,
        "verdict": _verdict(score, raw.get("verdict")),
        "summary": summary.strip(),
        "strengths": strengths,
        "gaps": gaps,
        "model_answer": model_answer.strip(),
        "follow_up_questions": follow_ups,
        "next_steps": next_steps,
    }


# ---------------------------------------------------------------------------
# Offline heuristic coach (demo mode and provider fallback)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+#.-]{2,}")
_STOPWORDS = {
    "the", "and", "that", "with", "this", "your", "you", "for", "are", "how", "what",
    "when", "why", "would", "could", "should", "from", "into", "about", "than", "then",
    "have", "has", "had", "not", "but", "can", "will", "its", "their", "they", "them",
    "use", "using", "used", "also", "such", "more", "most", "some", "any", "all",
}


def _keywords(text: str) -> List[str]:
    seen = []
    for token in _WORD_RE.findall(text.lower()):
        if token in _STOPWORDS or len(token) < 4:
            continue
        if token not in seen:
            seen.append(token)
    return seen


def mock_feedback(question: Dict[str, Any], answer: str) -> Dict[str, Any]:
    answer = (answer or "").strip()
    words = answer.split()
    word_count = len(words)
    lower = answer.lower()
    criteria = question.get("criteria", [])
    category = question.get("category", "")

    covered: List[str] = []
    missed: List[str] = []
    for item in criteria:
        keys = _keywords(item)
        hits = sum(1 for k in keys if k in lower)
        ratio = hits / len(keys) if keys else 0.0
        if ratio >= 0.34:
            covered.append(item)
        else:
            missed.append(item)

    coverage = len(covered) / len(criteria) if criteria else 0.0
    length_factor = min(1.0, word_count / 120.0)
    signal_words = [
        "complexity", "trade-off", "tradeoff", "because", "for example", "e.g.",
        "edge case", "scale", "cache", "index", "latency", "test", "why",
    ]
    signal_hits = sum(1 for s in signal_words if s in lower)
    signal_factor = min(1.0, signal_hits / 5.0)
    structure = 1.0 if ("\n" in answer or re.search(r"(^|\s)(1[.)]|first|second|finally|then)(\s|$)", lower)) else 0.0

    raw_score = 1.5 + 5.0 * coverage + 2.0 * length_factor + 1.0 * signal_factor + 0.5 * structure
    score = int(max(1, min(9, round(raw_score))))
    if coverage == 0:
        score = min(score, 3)
    elif coverage < 0.2:
        score = min(score, 4)

    strengths: List[str] = []
    if covered:
        strengths.append("You addressed: " + covered[0].lower() + ".")
    if len(covered) > 1:
        strengths.append("You also covered: " + covered[1].lower() + ".")
    if word_count >= 90:
        strengths.append("Your answer has enough detail to evaluate (%d words)." % word_count)
    else:
        strengths.append("Your answer is concise and focused.")
    if signal_hits:
        strengths.append("You referenced engineering signals such as trade-offs, complexity, or edge cases.")
    if not strengths:
        strengths.append("You made a start — the next step is adding concrete detail.")

    gaps: List[str] = []
    for item in missed[:3]:
        gaps.append("Missing or underdeveloped: " + item[0].lower() + item[1:] + ".")
    if word_count < 60:
        gaps.append("The answer is short; aim for 120+ words with a concrete example.")
    if not gaps:
        gaps.append("Push further on failure modes and what you would do differently.")

    if category == "behavioral":
        follow_ups = [
            "What would you do differently if you faced the same situation again?",
            "How did you measure whether your actions worked?",
            "What did your teammates or manager say about the outcome?",
        ]
        next_steps = [
            "Rewrite the story so it fits STAR in under two minutes.",
            "Add one measurable result to the end of the story.",
        ]
    else:
        follow_ups = [
            "What would change if the input were 100x larger?",
            "What is the most likely failure mode of your approach?",
            "How would you test this in production?",
        ]
        next_steps = [
            "Practice saying the complexity and trade-offs out loud.",
            "Write a short code sketch or diagram of your approach.",
        ]

    model_answer = "A strong answer would cover:\n" + "\n".join("- " + c for c in criteria)
    if category == "behavioral":
        model_answer = (
            "Structure the story with STAR:\n"
            + "\n".join("- " + c for c in criteria)
            + "\n- Finish with a measurable result and a short reflection."
        )

    if score >= 7:
        verdict = "Promising, needs polish"
    elif score >= 5:
        verdict = "Developing"
    else:
        verdict = "Needs more depth"

    return {
        "overall_score": score,
        "verdict": verdict,
        "summary": (
            "Offline heuristic review: your answer covered %d of %d rubric points across %d words. "
            "This mode does not read for nuance — add an API key for real AI feedback."
            % (len(covered), len(criteria), word_count)
        ),
        "strengths": strengths[:4],
        "gaps": gaps[:4],
        "model_answer": model_answer,
        "follow_up_questions": follow_ups,
        "next_steps": next_steps,
    }
