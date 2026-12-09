# AI Interview Prep

A role-based AI interview trainer. Pick the job you are interviewing for — **AI Engineer, Data
Scientist, Backend Engineer**, or any custom role you type — choose how many questions you want in
the session, and the app asks realistic interview questions for that role. Answer in your own words
or ask for coaching help when you're stuck, then get a scored review with strengths, gaps, a model
answer, likely follow-ups, and what to practice next.

Questions are **written by an LLM for your exact role** (in batches of four and cached locally), with
curated role-specific banks as a fallback. Progress and attempt history are saved locally.

Built with **FastAPI** (Python) + a dependency-free browser UI. Works with **Groq**, **OpenAI**, or
**Anthropic**, and runs in **offline demo mode** with no API key.

## Features

- **Target-role practice**: 12 preset roles plus a free-text custom role field. Custom roles are
  matched to the closest question family, so "Senior NLP Engineer" still gets relevant questions.
- **AI-written questions**: the backend asks the LLM for a fresh batch of role-specific questions
  (hands-on, design/scenario, and behavioral), each with hidden hints and a scoring rubric.
- **Curated fallback**: ~70 hand-written questions across AI/ML, data, backend, frontend, full-stack,
  DevOps/SRE, mobile, security, QA, and product — so the app works with no API key.
- **Scored feedback**: score out of 10, verdict, summary, strengths, gaps, model answer, follow-up
  questions, and next steps.
- **AI help when you're stuck**: ask for coaching and get an encouraging nudge, a step-by-step way
  to approach the question, and one concrete next step. Then, only if you choose, reveal a full
  model answer. Works with the live LLM, and falls back to a structured offline coach in demo mode.
- **You choose the session length**: practice 3, 5, or 10 questions. A progress pill shows where you
  are, and a session summary appears at the end with your average score.
- **Hints on demand**, an attempt timer, word count, and `Cmd/Ctrl + Enter` to submit.
- **Progress by role**: total attempts, average score, per-role averages, and recent history stored
  in SQLite.
- **Graceful degradation**: if question generation, help, or evaluation fails, the app falls back to
  curated questions / the offline heuristic coach instead of erroring.

## Quick start

```bash
cd ai-interview-prep
./run.sh
```

Then open <http://127.0.0.1:8000>. The first run creates `.venv` and copies `.env.example` to `.env`.
Without an API key the app starts in **demo mode** using curated role questions and the offline
heuristic coach, so you can try it immediately.

### Enable AI-written questions and feedback

Edit `.env` and add one key:

```bash
# Groq (free tier available at https://console.groq.com/keys)
GROQ_API_KEY=gsk_...
# GROQ_MODEL=openai/gpt-oss-120b

# or OpenAI
OPENAI_API_KEY=sk-...
# OPENAI_MODEL=gpt-4o-mini

# or Anthropic
ANTHROPIC_API_KEY=sk-ant-...
# ANTHROPIC_MODEL=claude-sonnet-4-5
```

Restart the server. The provider badge in the header shows which model is active. If more than one
key is set, the app auto-detects Groq, then OpenAI, then Anthropic; you can force a provider with
`LLM_PROVIDER=groq|openai|anthropic|mock`.

## How it works

1. You choose a role (or type one), a difficulty, and how many questions you want in the session.
2. `POST /api/question` looks for cached AI-generated questions for that exact role and difficulty.
   If none are available, it asks the LLM for a batch of four questions with rubrics, saves them to
   SQLite, and returns one. Subsequent questions for that role come instantly from the batch.
3. If you are stuck, `POST /api/questions/{id}/help` returns coaching: an encouraging line, a short
   approach, and a concrete next step. It deliberately does not reveal the model answer or dump the
   rubric.
4. You submit an answer to `POST /api/evaluate`.
5. The backend sends the question, its hidden rubric, and your answer to the LLM, which returns
   strict JSON. The response is normalized (scores clamped to 0–10, missing fields filled).
6. The attempt is saved to SQLite and shown in the UI with per-role progress. After your chosen
   number of questions, the UI shows a session summary with your average score.

Recently seen question IDs are sent back by the browser so the next question avoids repeats in the
current session. Generated questions are pruned automatically so the local database stays small.

### Demo mode (no key)

`app/llm.py` includes a deterministic offline coach. It scores answers using word count, rubric
keyword coverage, engineering signal words (trade-offs, complexity, edge cases, examples), and
structure. The same offline mode powers "I'm stuck" help, using the question's hints and a general
answer structure. It is intentionally simple and is **not** a substitute for the LLM review — it
exists so the app is runnable out of the box and resilient when the API is down.

## Roles and curated families

| Role | Curated question family |
| --- | --- |
| AI Engineer, ML Engineer | AI / LLM systems, evaluation, MLOps |
| Data Scientist, Data Engineer | experimentation, SQL, pipelines, modeling |
| Backend Engineer | APIs, databases, distributed systems |
| Frontend Engineer | performance, accessibility, React, rendering |
| Full-Stack Engineer | backend + frontend mix, auth, realtime |
| DevOps / SRE | Kubernetes, CI/CD, incidents, capacity |
| Mobile Engineer | offline sync, lifecycle, performance, releases |
| Security Engineer | threat modeling, AppSec, secrets, authz |
| QA / SDET | test strategy, automation, API testing |
| Technical Product Manager | prioritization, metrics, discovery |

Roles that do not match a preset are inferred by keyword (for example, "iOS Developer" → mobile,
"GenAI Engineer" → AI). Unknown roles fall back to the general software-engineering bank.

## Project structure

```
ai-interview-prep/
├── app/
│   ├── main.py              # FastAPI routes and app setup
│   ├── llm.py               # question generation, evaluation, offline coach
│   ├── questions.py         # roles, family inference, curated selection
│   └── db.py                # generated-question cache, history, stats
├── data/
│   ├── questions.json       # general curated bank
│   └── role_questions.json  # role-specific curated bank
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/
│   ├── test_app.py
│   ├── test_llm.py
│   └── test_db.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── run.sh
```

## Adding curated questions

Add an object to `data/role_questions.json`:

```json
{
  "id": "ai-example",
  "family": "ai",
  "difficulty": "medium",
  "focus": "RAG systems",
  "title": "Question title",
  "prompt": "What you ask the candidate.",
  "tags": ["RAG", "retrieval"],
  "hints": ["First nudge", "Second nudge", "Third nudge"],
  "criteria": [
    "Key point a strong answer must cover",
    "Another rubric point"
  ]
}
```

`family` must be one of `ai`, `data`, `backend`, `frontend`, `fullstack`, `devops`, `mobile`,
`security`, `qa`, `pm` (or omit it and add to `data/questions.json` as general). `difficulty` must be
`easy`, `medium`, or `hard`. `criteria` powers both the LLM rubric and offline scoring; keep each
point concrete and checkable. To add a preset role, edit `ROLE_PRESETS` in `app/questions.py`.

## API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Liveness probe (`{"status": "ok"}`) |
| GET | `/api/config` | Provider info, roles, difficulties, session lengths |
| POST | `/api/question` | Body: `{role, role_id?, difficulty?, exclude?}` → next question |
| GET | `/api/questions/{id}` | Public question (no rubric/hints) |
| GET | `/api/questions/{id}/hint?index=N` | Reveal a hint one at a time |
| POST | `/api/questions/{id}/help` | Body: `{answer?, role?}` → coaching when stuck |
| POST | `/api/questions/{id}/model-answer` | Body: `{role?}` → one strong sample answer |
| POST | `/api/evaluate` | Body: `{question_id, answer, role?}` → feedback |
| GET | `/api/history?limit=N` | Recent attempts |
| GET | `/api/attempts/{id}` | Full saved attempt with feedback |
| DELETE | `/api/history` | Clear attempt history |
| GET | `/api/stats` | Totals and per-role averages |

Interactive docs are available at <http://127.0.0.1:8000/docs>.

## Development

```bash
cd ai-interview-prep
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest
uvicorn app.main:app --reload --port 8000
```

The app targets Python 3.9+.

## Deploy to Render

The repo includes a `render.yaml` blueprint and a `Dockerfile`.

### Option 1: Render Blueprint (recommended)

1. Push this folder to GitHub with `app/`, `static/`, `data/`, `requirements.txt`, and
   `render.yaml` at the repo root.
2. In Render, choose **New → Blueprint**, connect the repo, and apply.
3. When prompted, paste your `GROQ_API_KEY`.
4. Render uses `/health` as the health check and starts the app with
   `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.

### Option 2: Manual Web Service

- **Runtime:** Python
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health check path:** `/health`
- **Environment variables:**
  - `PYTHON_VERSION=3.12.6`
  - `LLM_PROVIDER=groq`
  - `GROQ_MODEL=openai/gpt-oss-120b`
  - `GROQ_API_KEY=<your key>` (mark it as a secret)

You can also deploy the included `Dockerfile`; set the same environment variables.

### Persistent history

Render's free services use an ephemeral filesystem, so `data/attempts.db` resets on restart or
redeploy. For persistent history, use a paid instance type with a disk mounted at `/var/data` and
set `INTERVIEW_DB=/var/data/attempts.db`. Add this to `render.yaml`:

```yaml
    plan: starter
    disk:
      name: data
      mountPath: /var/data
      sizeGB: 1
    envVars:
      - key: INTERVIEW_DB
        value: /var/data/attempts.db
```

Never put real keys in `.env` or `.env.example`; set them in the Render dashboard.

### Warning for public deployments

A public URL lets anyone use your Groq quota and view the shared history. Add authentication and
rate limiting before sharing it widely.

## Notes and limits

- Attempts and the generated-question cache live in `data/attempts.db`. Deleting the file resets
  both. The **clear** button in the UI only clears attempt history.
- Answers are capped at 20,000 characters. Generated question batches are cached per role; clear
  history or delete the DB if you want fresh questions before the cache is pruned.
- The prompt asks for calibrated scoring, but LLM scores are coaching signals, not hiring decisions.
- For a shared/deployed version, add authentication, rate limiting, per-user storage, and use
  environment secrets instead of `.env`.

## Ideas for v2

- Timed full mock interview with a detailed final report and per-skill breakdown.
- Resume/JD upload so questions target the actual job description.
- Voice answers with speech-to-text plus pace and filler-word feedback.
- Sandboxed code execution for coding questions.
- Exportable progress reports and spaced repetition of weak skill areas.
