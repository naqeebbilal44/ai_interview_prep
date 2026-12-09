import asyncio
import os

import pytest

from app import llm, questions


def test_extract_json_handles_fences_and_prose():
    assert llm._extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm._extract_json('Sure! Here is the review: {"a": 2} hope it helps') == {"a": 2}


def test_extract_json_rejects_garbage():
    with pytest.raises(llm.LLMError):
        llm._extract_json("not json at all")


def test_normalize_clamps_and_fills_defaults():
    question = questions.get_curated("c-two-sum")
    feedback = llm._normalize(
        {
            "overall_score": 42,
            "verdict": "",
            "strengths": "Good complexity\nClear example",
            "gaps": [],
            "model_answer": "",
        },
        question,
        "answer",
    )
    assert feedback["overall_score"] == 10
    assert feedback["verdict"] == "Strong hire signal"
    assert feedback["strengths"] == ["Good complexity", "Clear example"]
    assert feedback["gaps"]
    assert feedback["model_answer"].startswith("A strong answer would cover:")
    assert feedback["follow_up_questions"]


def test_mock_feedback_is_bounded_and_relevant():
    question = questions.get_curated("sd-url-shortener")
    weak = llm.mock_feedback(question, "I would use a database.")
    strong = llm.mock_feedback(
        question,
        "I would define create and redirect APIs. For key generation I would use a counter with base62 "
        "encoding to avoid collisions. Reads go through Redis as a cache, storage is a sharded KV store, "
        "and I would add read replicas, rate limiting and analytics. Trade-offs: 301 vs 302 caching, "
        "sharding by key, and handling hot URLs. Edge cases include collisions, expiry and abuse.",
    )
    assert 0 <= weak["overall_score"] <= 10
    assert 0 <= strong["overall_score"] <= 10
    assert strong["overall_score"] > weak["overall_score"]


def test_normalize_generated_questions():
    raw = {
        "questions": [
            {
                "title": "Design a RAG pipeline",
                "focus": "RAG systems",
                "difficulty": "hard",
                "prompt": "Design retrieval for enterprise docs.",
                "tags": ["RAG", "embeddings"],
                "hints": ["Start with ingestion", "Think retrieval"],
                "criteria": ["Chunking", "Retrieval", "Evaluation", "Citations"],
            },
            {
                "title": "",
                "prompt": "Missing title is dropped.",
                "criteria": ["a", "b"],
            },
            {
                "title": "Design a RAG pipeline",
                "prompt": "Duplicate title is dropped.",
                "criteria": ["a", "b"],
            },
        ]
    }
    result = llm._normalize_generated(raw, "AI Engineer", "medium", 4)
    assert len(result) == 1
    question = result[0]
    assert question["id"].startswith("gen_")
    assert question["role"] == "AI Engineer"
    assert question["source"] == "ai"
    assert question["difficulty"] == "hard"
    assert question["focus"] == "RAG systems"
    assert len(question["criteria"]) == 4


def test_normalize_generated_applies_defaults():
    raw = {
        "questions": [
            {"title": "Debug a slow API", "prompt": "Walk through your approach.", "criteria": ["Profiling", "Indexes"]}
        ]
    }
    result = llm._normalize_generated(raw, "Backend Engineer", "medium", 4)
    assert len(result) == 1
    assert result[0]["difficulty"] == "medium"
    assert result[0]["focus"] == "General"
    assert result[0]["hints"] == []


def test_generation_requires_live_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    with pytest.raises(llm.LLMError):
        asyncio.run(llm.generate_questions("AI Engineer", None, 2))


def test_generation_prompt_includes_role_and_types():
    prompt = llm.build_generation_prompt("AI Engineer", "hard", 4, ["Old question"])
    assert "AI Engineer" in prompt
    assert "hard" in prompt
    assert "Old question" in prompt
    assert "behavioral" in prompt


def test_help_prompt_includes_question_and_partial_answer():
    question = dict(questions.get_curated("ai-rag-design"))
    question["role"] = "AI Engineer"
    prompt = llm.build_help_prompt(question, "I would start with the documents")
    assert "AI Engineer" in prompt
    assert "Design a RAG system" in prompt
    assert "I would start with the documents" in prompt
    assert "do not write their response" in prompt.lower()


def test_mock_help_is_structured_and_role_aware():
    question = dict(questions.get_curated("ai-rag-design"))
    question["role"] = "AI Engineer"
    advice = llm.mock_help(question)
    assert advice["encouragement"]
    assert len(advice["approach"]) >= 3
    assert any("RAG" in item or "retrieval" in item.lower() for item in advice["approach"])
    assert advice["next_step"]


def test_help_candidate_uses_offline_coach(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    question = dict(questions.get_curated("ai-rag-design"))
    question["role"] = "AI Engineer"
    result = asyncio.run(llm.help_candidate(question, "a partial thought"))
    assert result.provider == "mock"
    assert result.advice["approach"]
    assert result.advice["next_step"]


def test_model_answer_prompt_includes_question_and_rubric():
    question = dict(questions.get_curated("ai-rag-design"))
    question["role"] = "AI Engineer"
    prompt = llm.build_model_answer_prompt(question)
    assert "AI Engineer" in prompt
    assert "Design a RAG system" in prompt
    assert "internal rubric" in prompt.lower()
    assert "trade-off" in prompt.lower()
    assert "first person" in prompt.lower()


def test_model_answer_uses_offline_coach(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    question = dict(questions.get_curated("ai-rag-design"))
    question["role"] = "AI Engineer"
    result = asyncio.run(llm.write_model_answer(question))
    assert result.provider == "mock"
    assert len(result.answer.split()) >= 20


def test_model_answer_falls_back_on_provider_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    question = dict(questions.get_curated("ai-rag-design"))
    question["role"] = "AI Engineer"
    result = asyncio.run(llm.write_model_answer(question))
    assert result.degraded is True
    assert result.provider == "mock"
    assert "GROQ_API_KEY" in result.note
    assert result.answer


def test_normalize_help_fills_defaults():
    question = dict(questions.get_curated("ai-rag-design"))
    advice = llm._normalize_help({"approach": ["Clarify the goal"]}, question)
    assert advice["approach"] == ["Clarify the goal"]
    assert advice["encouragement"]
    assert advice["next_step"]


def test_evaluation_prompt_includes_role_context():
    question = dict(questions.get_curated("ai-rag-design"))
    question["role"] = "AI Engineer"
    prompt = llm.build_user_prompt(question, "My answer")
    assert "AI Engineer" in prompt
    assert "RAG / LLM systems" in prompt
    assert "Design a RAG system" in prompt
    assert "My answer" in prompt


def test_provider_failure_falls_back_to_mock(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    question = questions.get_curated("c-two-sum")
    result = asyncio.run(llm.evaluate(question, "A reasonably detailed answer with trade-offs and complexity."))
    assert result.degraded is True
    assert result.provider == "mock"
    assert "OPENAI_API_KEY" in result.note
    assert result.feedback["overall_score"] >= 0


def test_groq_is_auto_detected(monkeypatch):
    for name in ("LLM_PROVIDER", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert llm.active_provider() == "groq"
    assert llm.active_model("groq") == "openai/gpt-oss-120b"


def test_groq_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")
    assert llm.active_model("groq") == "llama-3.1-8b-instant"


def test_groq_failure_falls_back_to_mock(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    question = questions.get_curated("c-two-sum")
    result = asyncio.run(llm.evaluate(question, "A reasonably detailed answer with trade-offs and complexity."))
    assert result.degraded is True
    assert result.provider == "mock"
    assert "GROQ_API_KEY" in result.note
    assert result.feedback["overall_score"] >= 0


def test_groq_call_uses_openai_compatible_endpoint(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "{\"ok\": true}"}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["body"] = json
            return FakeResponse()

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(llm.httpx, "AsyncClient", FakeClient)

    text = asyncio.run(llm._call_groq("llama-3.3-70b-versatile", "prompt", "system", 100))
    assert text == "{\"ok\": true}"
    assert captured["url"] == llm.GROQ_URL
    assert captured["headers"]["Authorization"] == "Bearer gsk_test"
    assert captured["body"]["model"] == "llama-3.3-70b-versatile"
    assert "response_format" not in captured["body"]
