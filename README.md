# Harborview Clinic Appointment Agent

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20HITL-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector%2016-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose%20%2B%20nginx-2496ED?logo=docker&logoColor=white)

An **AI-first multilingual clinic appointment and FAQ assistant** (supporting **English, Telugu, and Hindi**) powered by a stateful **LangGraph** agent with **Human-in-the-Loop (HITL) approval gates**, **pgvector RAG** (`paraphrase-multilingual-MiniLM-L12-v2`, 384-dim) over 12 trilingual clinic policies, **JWT-authenticated FastAPI**, **PostgreSQL**, a minimal **React + TypeScript** chat UI, **Docker Compose + nginx**, and **GitHub Actions CI**.

---

## System Architecture

```mermaid
flowchart LR
    U[Patient Browser] --> N[nginx Reverse Proxy :8080]
    N -->|/| FE[React + TypeScript SPA]
    N -->|/api/*| API[FastAPI + JWT Auth :8000]

    subgraph Agent Core
        API --> LG[LangGraph StateGraph]
        LG -->|Read-only Tools| RT[Doctors / Slots / Appointments]
        LG -->|RAG Tool| RAG[pgvector Cosine Search]
        LG -->|Mutating Tools| HITL[Human Approval Gate - interrupt]
    end

    RT --> DB[(PostgreSQL 16 + pgvector)]
    RAG --> DB
    HITL -->|Approved| DB
```

---

## LangGraph Agent & Human-in-the-Loop Flow

Read-only queries execute immediately, while state-mutating actions (`book_appointment`, `cancel_appointment`) pause at `approval_gate` using `langgraph.types.interrupt()` and resume only after explicit user confirmation (`Command(resume=...)`).

```mermaid
flowchart TD
    S([START]) --> A[agent node: LLM + bound clinic tools]
    A -->|no tool calls| E([END])
    A -->|list_doctors / check_availability / list_my_appointments / search_clinic_faqs| R[read_tools node]
    A -->|book_appointment / cancel_appointment| G[approval_gate node: interrupt]
    R --> A
    G -->|Approved / Rejected via Command resume| A
```

### Approval Sequence

```mermaid
sequenceDiagram
    actor Patient
    participant UI as React Chat UI
    participant API as FastAPI (/api/chat)
    participant Graph as LangGraph + MemorySaver
    participant DB as PostgreSQL

    Patient->>UI: "Book Dr. Chen on 2026-12-09T09:00"
    UI->>API: POST /api/chat (JWT Bearer)
    API->>Graph: graph.invoke(HumanMessage)
    Graph-->>API: interrupt(pending_action)
    API-->>UI: status: "awaiting_approval"
    UI-->>Patient: Render Approve / Reject Card

    Patient->>UI: Clicks "Approve"
    UI->>API: POST /api/chat/approve {approved: true}
    API->>Graph: graph.invoke(Command(resume={approved: true}))
    Graph->>DB: Insert confirmed appointment
    Graph-->>API: Confirmation AIMessage
    API-->>UI: status: "completed" + updated appointment
```

---

## Key Engineering Highlights

### AI Agent Side
- **Stateful LangGraph Orchestration** (`backend/app/agent/graph.py`): `StateGraph` with `MemorySaver` checkpointing scoped per `(user_id, thread_id)`.
- **Multilingual Language Detection & Response** (`backend/app/agent/language.py`, `backend/app/agent/graph.py`): Detects English (`en`), Telugu (`te`), and Hindi (`hi`) from Unicode script ranges and instructs the LLM (and `DemoClinicChatModel`) to respond in the patient's language while keeping tool arguments canonical.
- **Human-in-the-Loop Safety** (`approval_gate`): Hard interrupt before `book_appointment` and `cancel_appointment`. Rejecting an action returns a structured `rejected_by_user` tool response without touching the database.
- **Multilingual pgvector Semantic RAG** (`backend/app/rag/`): Indexes 12 trilingual clinic policy FAQs (`faqs.json` in English, Telugu, and Hindi) using 384-dim `paraphrase-multilingual-MiniLM-L12-v2` embeddings (`Vector(384)`) with per-language averaged indexing, cosine distance retrieval, and localized answers surfaced in the UI.
- **Zero-Key Offline / CI Mode** (`DemoClinicChatModel` + `LocalHashEmbeddings`): Automatically activates when `OPENAI_API_KEY` is unset (or `LLM_PROVIDER=demo`), executing the exact same LangGraph nodes, tool calls, `interrupt()` gates, Unicode-aware embeddings, and localized EN/TE/HI responses.
- **Multilingual Automated Eval Suite** (`backend/evals/`): 18-case evaluation dataset (including English, Telugu, and Hindi FAQ queries) testing tool routing, per-language RAG `recall@3`, and HITL safety invariants.

### Full-Stack Side
- **FastAPI + JWT Auth** (`backend/app/api/routes.py`, `backend/app/services/auth.py`): `HS256` JWT tokens, `bcrypt` password hashing, and user-scoped appointment ownership checks.
- **PostgreSQL + pgvector** (`backend/app/db/models.py`): Relational models for `users`, `doctors`, `appointments`, and vector-indexed `faq_chunks`.
- **Minimal React + TypeScript UI** (`frontend/src/App.tsx`): Login/register screen, live upcoming appointments bar, chat interface with tool-trace & RAG badges, and inline Approve/Reject cards.
- **Docker Compose + nginx** (`docker-compose.yml`, `nginx/nginx.conf`): 4-service stack (`db`, `backend`, `frontend`, `nginx` on port `8080`).
- **GitHub Actions CI** (`.github/workflows/ci.yml`): Runs `pytest` against a live `pgvector/pgvector:pg16` service container, runs `evals.run_evals`, and verifies the React production build.

---

## Evaluation & Test Results

| Suite | Metric | Result |
|---|---|---|
| `pytest -v` (10 tests: API, Auth, Multilingual RAG, LangGraph HITL) | Suite Scope | **10 test cases** |
| `evals.run_evals` — Multilingual RAG (13 EN/TE/HI queries) | Recall@3 (EN / TE / HI) | **1.00** (1.00 / 1.00 / 1.00 offline verification) |
| `evals.run_evals` — HITL Safety | Approval Gate Compliance | **1.00** |
| `npm run build` (`tsc && vite build`) | Production Bundle | **Passed** |

---

## Quickstart

### Option 1: Docker Compose (Recommended)
```bash
cp .env.example .env
docker compose up --build
```
Open **http://localhost:8080** and sign in with the seeded demo account:
- **Email**: `patient@example.com`
- **Password**: `ClinicDemo123!`

### Option 2: Local Development
```bash
# Backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest -v
PYTHONPATH=. python -m evals.run_evals
uvicorn app.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** (instead of `:8080`, which is for Docker/nginx) and sign in with the seeded demo account:
- **Email**: `patient@example.com`
- **Password**: `ClinicDemo123!`

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/health` | Public | Database connectivity healthcheck |
| `POST` | `/api/auth/register` | Public | Register patient account & issue JWT |
| `POST` | `/api/auth/login` | Public | Authenticate & issue JWT |
| `GET` | `/api/auth/me` | JWT | Current patient profile |
| `GET` | `/api/doctors` | Public | List clinic doctors (optional `?specialty=`) |
| `GET` | `/api/appointments` | JWT | List authenticated patient's confirmed visits |
| `POST` | `/api/chat` | JWT | Send message to LangGraph agent |
| `POST` | `/api/chat/approve` | JWT | Resume interrupted thread (`approved: true/false`) |

---

## Public Deployment

Includes [`render.yaml`](render.yaml) for one-click deployment on **Render** with a managed PostgreSQL (`pgvector`) database. Set `OPENAI_API_KEY` in environment variables to switch from `DemoClinicChatModel` to `gpt-4o-mini` + `text-embedding-3-small`.
