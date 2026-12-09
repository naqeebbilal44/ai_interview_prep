"""Role-based question bank: presets, role inference, and curated fallback."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
GENERAL_FILE = DATA_DIR / "questions.json"
ROLE_FILE = DATA_DIR / "role_questions.json"

CATEGORY_LABELS = {
    "coding": "Coding & algorithms",
    "system-design": "System design",
    "sql": "SQL & databases",
    "fundamentals": "CS fundamentals",
    "behavioral": "Behavioral",
}

DIFFICULTIES = ["easy", "medium", "hard"]

# Roles shown in the picker. `family` selects the curated fallback pool; the
# exact label is also sent to the LLM so generated questions match the title.
ROLE_PRESETS: List[Dict[str, str]] = [
    {"id": "ai-engineer", "label": "AI Engineer", "family": "ai", "description": "LLMs, RAG, evaluation, ML systems"},
    {"id": "ml-engineer", "label": "ML Engineer", "family": "ai", "description": "Training, serving, monitoring models"},
    {"id": "data-scientist", "label": "Data Scientist", "family": "data", "description": "Experiments, metrics, modeling"},
    {"id": "data-engineer", "label": "Data Engineer", "family": "data", "description": "Pipelines, warehouses, streaming"},
    {"id": "backend-engineer", "label": "Backend Engineer", "family": "backend", "description": "APIs, databases, distributed systems"},
    {"id": "frontend-engineer", "label": "Frontend Engineer", "family": "frontend", "description": "UI, performance, accessibility"},
    {"id": "full-stack-engineer", "label": "Full-Stack Engineer", "family": "fullstack", "description": "End-to-end product engineering"},
    {"id": "devops-sre", "label": "DevOps / SRE", "family": "devops", "description": "Infra, reliability, incidents"},
    {"id": "mobile-engineer", "label": "Mobile Engineer", "family": "mobile", "description": "iOS, Android, offline sync"},
    {"id": "security-engineer", "label": "Security Engineer", "family": "security", "description": "AppSec, threat modeling, auth"},
    {"id": "qa-engineer", "label": "QA / SDET", "family": "qa", "description": "Test strategy, automation, quality"},
    {"id": "product-manager", "label": "Technical Product Manager", "family": "pm", "description": "Prioritization, metrics, trade-offs"},
]

FAMILY_KEYWORDS: Sequence[Sequence[Any]] = [
    ("fullstack", ["full stack", "full-stack", "fullstack"]),
    ("mobile", ["mobile", "ios", "android", "flutter", "react native", "swift", "kotlin"]),
    (
        "ai",
        [
            "ai", "ml", "machine learning", "deep learning", "nlp", "llm", "genai",
            "generative", "computer vision", "mlops", "ai engineer", "research scientist",
        ],
    ),
    ("data", ["data scientist", "data analyst", "data engineer", "analytics", "business intelligence", "bi "]),
    ("security", ["security", "appsec", "penetration", "pen test", "infosec", "cybersecurity", "red team"]),
    ("devops", ["devops", "sre", "site reliability", "infrastructure", "cloud", "platform", "kubernetes", "sysadmin"]),
    ("qa", ["qa", "sdet", "quality assurance", "test engineer", "automation engineer"]),
    ("pm", ["product manager", "program manager", "product owner", "tpm", "pm"]),
    ("frontend", ["frontend", "front-end", "front end", "react", "angular", "vue", "ui engineer", "web developer"]),
    ("backend", ["backend", "back-end", "back end", "server-side", "api engineer", "java", "golang", "node"]),
]

FAMILY_MEMBERS: Dict[str, List[str]] = {
    "fullstack": ["fullstack", "backend", "frontend"],
}


def _load(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["questions"]


GENERAL: List[Dict[str, Any]] = _load(GENERAL_FILE)
ROLE_QUESTIONS: List[Dict[str, Any]] = _load(ROLE_FILE)

_BY_ID: Dict[str, Dict[str, Any]] = {}
for _q in GENERAL + ROLE_QUESTIONS:
    _BY_ID[_q["id"]] = _q

_PRESET_BY_ID = {role["id"]: role for role in ROLE_PRESETS}


def normalize_role(role: str) -> str:
    return re.sub(r"\s+", " ", (role or "").strip())[:80]


def infer_family(role: str) -> str:
    text = normalize_role(role).lower()
    if not text:
        return "general"
    for family, keywords in FAMILY_KEYWORDS:
        for keyword in keywords:
            if len(keyword) <= 3:
                if re.search(r"\b" + re.escape(keyword) + r"\b", text):
                    return family
            elif keyword in text:
                return family
    return "general"


def family_for_role(role: str, role_id: Optional[str] = None) -> str:
    if role_id and role_id in _PRESET_BY_ID:
        return _PRESET_BY_ID[role_id]["family"]
    return infer_family(role)


def curated_count(family: str) -> int:
    members = FAMILY_MEMBERS.get(family, [family])
    return sum(1 for q in ROLE_QUESTIONS if q["family"] in members) or len(GENERAL)


def roles_payload() -> List[Dict[str, Any]]:
    return [
        {
            "id": role["id"],
            "label": role["label"],
            "family": role["family"],
            "description": role["description"],
            "curated_count": curated_count(role["family"]),
        }
        for role in ROLE_PRESETS
    ]


def get_curated(question_id: str) -> Optional[Dict[str, Any]]:
    return _BY_ID.get(question_id)


def focus_for(question: Dict[str, Any]) -> str:
    focus = question.get("focus")
    if focus:
        return str(focus)
    return CATEGORY_LABELS.get(question.get("category", ""), "General")


def public(question: Dict[str, Any]) -> Dict[str, Any]:
    """Question payload safe to send to the browser (no rubric or hints)."""
    return {
        "id": question["id"],
        "role": question.get("role", ""),
        "focus": focus_for(question),
        "difficulty": question["difficulty"],
        "title": question["title"],
        "prompt": question["prompt"],
        "tags": question.get("tags", []),
        "source": question.get("source", "curated"),
        "difficulty_relaxed": bool(question.get("difficulty_relaxed", False)),
    }


def pick_curated(
    role: str,
    family: str,
    difficulty: Optional[str],
    exclude_ids: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Pick a role-appropriate curated question, relaxing difficulty if needed."""
    members = FAMILY_MEMBERS.get(family, [family])
    pool = [q for q in ROLE_QUESTIONS if q["family"] in members]
    using_general = False

    if not pool:
        pool = list(GENERAL)
        using_general = True

    if not pool:
        return None

    relaxed = False
    if difficulty:
        narrowed = [q for q in pool if q["difficulty"] == difficulty]
        if narrowed:
            pool = narrowed
        else:
            relaxed = True

    excluded = set(exclude_ids)
    fresh = [q for q in pool if q["id"] not in excluded]
    chosen = random.choice(fresh or pool)

    result = dict(chosen)
    result["role"] = role
    result["focus"] = focus_for(chosen)
    result["source"] = "curated"
    result["difficulty_relaxed"] = relaxed and not using_general and chosen["difficulty"] != difficulty
    return result
