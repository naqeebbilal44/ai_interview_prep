import sqlite3


def _legacy_db(path):
    conn = sqlite3.connect(str(path))
    conn.execute(
        """
        CREATE TABLE attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question_id TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            answer TEXT NOT NULL,
            score REAL NOT NULL,
            verdict TEXT NOT NULL,
            feedback_json TEXT NOT NULL,
            provider TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO attempts
        (created_at, question_id, title, category, difficulty, answer, score, verdict, feedback_json, provider)
        VALUES ('2025-01-01T00:00:00+00:00', 'c-two-sum', 'Two sum', 'coding', 'easy', 'answer', 6.0, 'Developing', '{}', 'mock')
        """
    )
    conn.commit()
    conn.close()


def test_migrates_v1_attempts_table(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    _legacy_db(path)
    monkeypatch.setenv("INTERVIEW_DB", str(path))

    from app import db

    db.init_db()
    items = db.list_attempts()
    assert len(items) == 1
    assert items[0]["role"] == "General"
    assert items[0]["focus"] == "coding"

    question = {
        "id": "gen_abc",
        "title": "New question",
        "role": "AI Engineer",
        "focus": "RAG",
        "difficulty": "medium",
    }
    feedback = {"overall_score": 7, "verdict": "Promising"}
    attempt_id = db.save_attempt(question, "a solid answer", feedback, "mock")
    assert attempt_id > 0
    assert db.get_attempt(attempt_id)["role"] == "AI Engineer"


def test_generated_question_pool(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERVIEW_DB", str(tmp_path / "pool.db"))

    from app import db

    db.init_db()
    questions = [
        {
            "id": "gen_one",
            "role": "AI Engineer",
            "focus": "RAG",
            "difficulty": "medium",
            "title": "One",
            "prompt": "Prompt",
            "hints": ["h"],
            "criteria": ["c1", "c2"],
            "source": "ai",
        },
        {
            "id": "gen_two",
            "role": "AI Engineer",
            "focus": "Evals",
            "difficulty": "hard",
            "title": "Two",
            "prompt": "Prompt",
            "hints": [],
            "criteria": ["c1", "c2"],
            "source": "ai",
        },
    ]
    db.save_generated_questions(questions)

    assert len(db.generated_questions("AI Engineer")) == 2
    assert len(db.generated_questions("AI Engineer", "hard")) == 1
    assert db.get_generated_question("gen_one")["title"] == "One"
