import os
import tempfile

os.environ["LLM_PROVIDER"] = "mock"
os.environ["INTERVIEW_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("GROQ_API_KEY", None)

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _ask(client, role, difficulty=None, role_id=None, exclude=None):
    return client.post(
        "/api/question",
        json={
            "role": role,
            "role_id": role_id,
            "difficulty": difficulty,
            "exclude": exclude or [],
        },
    )


def test_config_lists_roles(client):
    resp = client.get("/api/config")
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"]["provider"] == "mock"
    assert len(data["roles"]) >= 10
    assert any(role["label"] == "AI Engineer" for role in data["roles"])
    assert data["generation"]["enabled"] is False


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_question_for_role(client):
    resp = _ask(client, "AI Engineer", role_id="ai-engineer")
    assert resp.status_code == 200
    data = resp.json()
    question = data["question"]
    assert question["role"] == "AI Engineer"
    assert question["focus"]
    assert question["source"] == "curated"
    assert "criteria" not in question
    assert "hints" not in question
    assert data["note"]


def test_custom_role_uses_inferred_family(client):
    resp = _ask(client, "Senior Machine Learning Engineer")
    assert resp.status_code == 200
    question = resp.json()["question"]
    assert question["role"] == "Senior Machine Learning Engineer"
    assert question["id"].startswith("ai-")


def test_unknown_role_falls_back_to_general_bank(client):
    resp = _ask(client, "Underwater Basket Weaver")
    assert resp.status_code == 200
    question = resp.json()["question"]
    assert question["role"] == "Underwater Basket Weaver"
    assert question["focus"]


def test_difficulty_relaxed_when_family_lacks_level(client):
    resp = _ask(client, "Data Scientist", difficulty="hard", role_id="data-scientist")
    assert resp.status_code == 200
    question = resp.json()["question"]
    assert question["id"].startswith("data-")
    assert question["difficulty"] in {"easy", "medium", "hard"}
    assert question["difficulty_relaxed"] is True


def test_hint_and_single_question(client):
    question = _ask(client, "Frontend Engineer").json()["question"]
    qid = question["id"]

    single = client.get(f"/api/questions/{qid}")
    assert single.status_code == 200
    assert single.json()["question"]["id"] == qid

    hint = client.get(f"/api/questions/{qid}/hint", params={"index": 0})
    assert hint.status_code == 200
    assert hint.json()["hint"]
    assert hint.json()["total"] >= 2

    assert client.get("/api/questions/nope/hint").status_code == 404
    assert client.get("/api/questions/nope").status_code == 404


def test_evaluate_flow_and_stats(client):
    question = _ask(client, "AI Engineer", role_id="ai-engineer").json()["question"]
    answer = (
        "For RAG I would ingest and chunk documents, embed them, and store vectors in an index. "
        "At query time I would retrieve candidates, rerank them, and pass the top chunks to the model "
        "with citations. I would evaluate retrieval recall separately from answer quality using a "
        "golden set, and add fallbacks for low-confidence answers. Trade-offs include chunk size, "
        "index cost, and latency, so I would cache embeddings and monitor drift."
    )
    resp = client.post(
        "/api/evaluate",
        json={"question_id": question["id"], "answer": answer, "role": "AI Engineer"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert 0 <= data["feedback"]["overall_score"] <= 10
    assert data["feedback"]["verdict"]
    assert data["feedback"]["model_answer"]
    assert data["attempt_id"] > 0

    history = client.get("/api/history").json()["attempts"]
    saved = next(item for item in history if item["id"] == data["attempt_id"])
    assert saved["role"] == "AI Engineer"

    stats = client.get("/api/stats").json()
    assert stats["total"] >= 1
    assert stats["by_role"][0]["role"] == "AI Engineer"

    attempt = client.get(f"/api/attempts/{data['attempt_id']}").json()["attempt"]
    assert attempt["question_id"] == question["id"]
    assert attempt["feedback"]["overall_score"] == data["feedback"]["overall_score"]


def test_live_generation_path_caches_questions(client, monkeypatch):
    from app import llm

    calls = {"count": 0}
    role = "Quantum Robotics Engineer"

    async def fake_generate(role_arg, difficulty, count=4, exclude_titles=None):
        calls["count"] += 1
        return [
            {
                "id": "gen_test_" + str(calls["count"]),
                "role": role_arg,
                "focus": "Robotics systems",
                "difficulty": "medium",
                "title": "Design a robot fleet scheduler",
                "prompt": "Design scheduling for a fleet of warehouse robots.",
                "tags": ["scheduling"],
                "hints": ["Think about contention"],
                "criteria": ["Task assignment", "Collision avoidance", "Failure recovery"],
                "source": "ai",
            }
        ]

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "generate_questions", fake_generate)

    first = _ask(client, role)
    assert first.status_code == 200
    data = first.json()
    assert data["source"] == "ai"
    assert data["question"]["role"] == role
    assert data["question"]["source"] == "ai"
    assert calls["count"] == 1

    second = _ask(client, role)
    assert second.status_code == 200
    assert second.json()["source"] == "ai"
    assert calls["count"] == 1

    qid = data["question"]["id"]
    evaluation = client.post(
        "/api/evaluate",
        json={"question_id": qid, "answer": "I would assign tasks with a market-based scheduler and handle collisions with reservations.", "role": role},
    )
    assert evaluation.status_code == 200
    body = evaluation.json()
    assert body["question"]["role"] == role
    assert body["degraded"] is True


def test_config_exposes_session_lengths(client):
    data = client.get("/api/config").json()
    assert data["session_lengths"] == [3, 5, 10]
    assert data["default_session_length"] == 5


def test_help_endpoint_returns_coaching_without_answer(client):
    question = _ask(client, "Frontend Engineer", role_id="frontend-engineer").json()["question"]
    resp = client.post(
        f"/api/questions/{question['id']}/help",
        json={"answer": "I think it is about rendering.", "role": "Frontend Engineer"},
    )
    assert resp.status_code == 200
    data = resp.json()
    advice = data["advice"]
    assert advice["encouragement"]
    assert len(advice["approach"]) >= 3
    assert advice["next_step"]
    assert data["provider"] == "mock"
    assert "criteria" not in advice
    assert "model_answer" not in advice


def test_help_endpoint_missing_question(client):
    resp = client.post("/api/questions/nope/help", json={"answer": ""})
    assert resp.status_code == 404


def test_model_answer_endpoint_returns_sample_answer(client):
    question = _ask(client, "Frontend Engineer", role_id="frontend-engineer").json()["question"]
    resp = client.post(
        f"/api/questions/{question['id']}/model-answer",
        json={"role": "Frontend Engineer"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["answer"].split()) >= 20
    assert data["provider"] == "mock"
    assert data["model"] == "heuristic"


def test_model_answer_endpoint_missing_question(client):
    resp = client.post("/api/questions/nope/model-answer", json={"role": "Frontend Engineer"})
    assert resp.status_code == 404


def test_too_short_answer_rejected(client):
    question = _ask(client, "Backend Engineer").json()["question"]
    resp = client.post(
        "/api/evaluate",
        json={"question_id": question["id"], "answer": "no", "role": "Backend Engineer"},
    )
    assert resp.status_code == 400


def test_clear_history(client):
    assert client.delete("/api/history").status_code == 200
    assert client.get("/api/stats").json()["total"] == 0
