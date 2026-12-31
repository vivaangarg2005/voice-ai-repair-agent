# HomeCare Voice AI Repair Agent

[![CI](https://github.com/vivaangarg2005/voice-ai-repair-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/vivaangarg2005/voice-ai-repair-agent/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/demo-live%20on%20Render-46E3B7?logo=render&logoColor=000)](https://voice-ai-repair-agent.onrender.com)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c)
![FastAPI](https://img.shields.io/badge/api-FastAPI-009688?logo=fastapi&logoColor=white)

> **Live Demo:** https://voice-ai-repair-agent.onrender.com *(Dashboard: `/` • Integration Design: `/docs/integration` • Flow Diagram: `/docs/flow` • Note: Render free tier may take ~30s to wake after idle.)*

A production-minded **multi-agent Voice AI confirmation, detail extraction, RAG FAQ, and technician scheduling system** built with **LangGraph**, **LangChain**, **RAG**, **PostgreSQL**, **MongoDB**, and **LangSmith**.

It processes **10 booked appliance repair visits** for tomorrow (`2026-12-29`), manages **3 skilled technicians** and a **4-customer waiting list**, supports **Hindi (Devanagari), Hinglish, and English** free text/speech inputs, prevents double-booking at the **database level**, and escalates safety, DND, ambiguous, conflicting, and ungrounded FAQ cases cleanly.

| Check | Status |
|---|---|
| Automated pytest suite | **18 / 18 passing** (`CI` runs on every push to `main`) |
| Core edge-case scenarios | **8 / 8 passing** (wrong key, no answer, cancel override, vague slot, full slot, burning smell, unknown cost, DND) |
| Double-booking guard | **DB-enforced** via `UNIQUE (technician_id, visit_date, slot_code)` + `UNIQUE (visit_id)` |
| LLM resilience | Structured output + deterministic safety backstop + 30s circuit breaker |
| Cloud hosting | Ready for 1-click deploy (`Dockerfile`, `render.yaml`, `Procfile`, `/healthz`) |

---

## Architecture & Visual Docs

- **LangGraph Flow Diagram:** [docs/flow_diagram.svg](docs/flow_diagram.svg) | [docs/flow_diagram.md](docs/flow_diagram.md)
- **One-Page Integration Design (No Code):** [docs/integration_design.html](docs/integration_design.html) *(open in browser → Print / Save PDF)* | [docs/integration_design.md](docs/integration_design.md)
- **8 Test Cases Report:** [outputs/TEST_CASES_REPORT.md](outputs/TEST_CASES_REPORT.md) | [outputs/test_cases_results.json](outputs/test_cases_results.json)
- **LangSmith Traces:** Live public runs — [Successful trace (`V001`)](https://aws.smith.langchain.com/public/1267ced3-3473-4a4b-90c7-a797bcc22636/r) | [Failed trace (`V004` double-booking guard)](https://aws.smith.langchain.com/public/ebcca6fb-fa7d-46ad-b239-c104cbc7c8af/r) *(local JSON snapshots: [successful_trace.json](outputs/traces/successful_trace.json) | [failed_trace.json](outputs/traces/failed_trace.json))*
- **Fine-Tuning Data (10 Hindi/Hinglish/English JSONL samples):** [data/finetuning_samples.jsonl](data/finetuning_samples.jsonl)
- **3-Minute Walkthrough Script:** [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md)
- **Architecture & Technical Q&A:** [docs/ARCHITECTURE_QA.md](docs/ARCHITECTURE_QA.md)

![LangGraph Flow Diagram](docs/flow_diagram.svg)

---

## Core Capabilities & Architecture

| Component | Implementation |
|---|---|
| **1. Calling agent** | `src/graph/workflow.py` (`calling_agent_node`): checks DND before dialing, plays `"Press 1 to confirm tomorrow's visit, 2 to cancel, 3 to reschedule."`, handles DTMF `1/2/3`, retries wrong keys (e.g., `7`) & `no_answer` up to configured caps, replies contextually, and logs every attempt idempotently to `call_responses`. |
| **2. Detail agent** | `src/llm/extractor.py` + `src/llm/guardrails.py`: LangChain `ChatPromptTemplate` + `with_structured_output(ExtractedVisitDetails)` converts Hindi (Devanagari), Hinglish, or English replies into validated JSON (`appliance_type`, `appliance_problem`, `address_landmark`, `preferred_time_slot`, `slot_code`, ambiguity, urgency, DND, question). Deterministic safety/DND/override backstop guarantees zero missed hazards. |
| **3. Decision agent** | `src/graph/workflow.py` (`decision_agent_node`) + `src/campaign.py`: matches technician **skills + zone + open slot**, frees slots on cancel/override/no-answer/wrong-key/DND, promotes **waiting list** customers by priority, detects full slots & offers open alternatives, routes urgent/unclear cases to human, and emits a **one-line reason** for every decision. |
| **4. RAG (FAQ & price list)** | `src/rag/faq_engine.py` over [data/knowledge_base/faq_and_pricing.md](data/knowledge_base/faq_and_pricing.md): hybrid TF-IDF (word + char_wb n-grams for Hinglish) answers routine cleaning/warranty/payment/policy questions with citations. For unlisted variable repair costs (`"How much will the repair cost?"`), it **abstains honestly** (`answered=False`) and escalates `P2_FAQ_GAP` to a human. |
| **5. LangGraph** | 6-node stateful `StateGraph` (`calling_agent` → `detail_agent` → `rag_faq` → `decision_agent` → `human_handoff` → `persist_session`) with conditional routing, append-only reducers for transcript/logs, and priority-tagged human handoff. |
| **6. LangSmith** | `scripts/run_langsmith_traces.py`: traces runs automatically when `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` are set, and exports **1 successful trace** (`V001` happy path + RAG FAQ) and **1 controlled failed trace** (`SlotConflictError` duplicate-slot rejection, or `--failure-mode llm_parse_error`). |
| **7. Fine-tuning JSONL** | `data/finetuning_samples.jsonl`: 10 validated chat-format JSONL examples (Hindi Devanagari, Hinglish, English) strictly verified against `ExtractedVisitDetails` via `pytest`. |
| **8. Integration design** | 1-page printable architecture blueprint covering REST APIs, HMAC-signed webhooks, DB tables, outbox sync, DLQ/retries/circuit breaker, TRAI/DND compliance, PII masking, and SLOs. |

---

## Why PostgreSQL vs MongoDB? (Data Placement Rationale)

| Store | What Lives Here | Why This Database Fits Best |
|---|---|---|
| **PostgreSQL** (`db/postgres/schema.sql`) | `customers` (DND flag), `technicians` (skills/zone), `time_slots`, `visits`, `waitlist`, `call_responses`, `final_schedule` | **Strict ACID guarantees, foreign keys, relational JOINs, and hard uniqueness constraints.** Scheduling a technician is a concurrency-sensitive invariant where two calls cannot claim the same slot. Enforcing `CONSTRAINT uq_technician_date_slot UNIQUE (technician_id, visit_date, slot_code)` and `UNIQUE (visit_id)` prevents double-booking **at the database layer**, even under race conditions. `call_responses.idempotency_key` deduplicates retried telephony webhooks. |
| **MongoDB** (`db/mongodb/init.js`) | `call_sessions`: variable-length `transcript` turns, nested `extracted_json`, `rag_interactions`, `agent_logs`, `decision_summary`, `routed_to_human` metadata | **Schema flexibility & document locality.** Real calls vary widely (a DND hang-up has 2 turns and no extracted JSON; a Hinglish reschedule + FAQ call has 6+ turns, RAG citations, confidence scores, and nested agent trace logs). Storing the complete call session as one document eliminates awkward multi-table joins and supports fast queue queries via the compound index `{ routed_to_human: 1, handoff_priority: 1, created_at: -1 }`. |

### Dual-Mode Zero-Friction Execution
- **Live PostgreSQL + MongoDB:** Run `docker compose up -d`, set `POSTGRES_URL` and `MONGO_URI` in `.env`, and the app automatically uses `psycopg` (PostgreSQL 16) + `pymongo` (MongoDB 7).
- **Local Zero-Setup Mode (default when env vars are blank):** Uses a **schema-identical local SQLite mirror** (enforcing the exact same `UNIQUE (technician_id, visit_date, slot_code)` constraint, foreign keys, and SQL join query) + a **Mongo-compatible JSONL document store** with dot-notation queries. Both CLI and dashboard explicitly display which backend mode is active.

### Demo Queries Included
- **PostgreSQL — Tomorrow's schedule by technician:** [db/postgres/queries.sql](db/postgres/queries.sql) (also executed live in `python main.py demo`).
- **MongoDB — Find cases sent to a human:** [db/mongodb/queries.js](db/mongodb/queries.js) (`db.call_sessions.find({ routed_to_human: true })`).

---

## Quick Setup & Run

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment (optional — works offline in mock mode too!)
Copy-Item .env.example .env
# Edit .env to enable GEMINI_API_KEY, LANGSMITH_API_KEY, POSTGRES_URL, or MONGO_URI
```

### Run Everything
```powershell
# Full 10-visit campaign + 4 waitlist fills + SQL & Mongo demo queries + double-booking proof
python main.py demo

# Run all 8 core scenario test cases and regenerate outputs/TEST_CASES_REPORT.md
python main.py test-cases

# Generate 1 successful + 1 controlled failed trace (uploads to LangSmith if API key set)
python main.py traces
# Optional alternative failed trace:
python scripts/run_langsmith_traces.py --failure-mode llm_parse_error

# Launch the interactive web dashboard (http://127.0.0.1:8000)
python main.py serve

# Run pytest verification suite
pytest -v
```

### Connecting Live PostgreSQL + MongoDB (Optional)
```powershell
docker compose up -d
# In .env:
# POSTGRES_URL=postgresql://postgres:postgres_dev_password@localhost:5432/repair_agent
# MONGO_URI=mongodb://admin:mongo_dev_password@localhost:27017/?authSource=admin
python main.py demo
```

### Uploading Live Traces to LangSmith
1. Create a free account at https://smith.langchain.com and generate an API key.
2. Add to `.env`:
   ```env
   LANGSMITH_TRACING=true
   LANGSMITH_ENDPOINT=https://api.smith.langchain.com  # or aws.api.smith.langchain.com / eu.api.smith.langchain.com
   LANGSMITH_API_KEY=lsv2_pt_...
   LANGSMITH_PROJECT=voice-ai-repair-agent
   ```
3. Run `python main.py traces`, open the `voice-ai-repair-agent` project in LangSmith, and toggle **"Share"** on both runs (`SUCCESSFUL_TRACE_V001_HAPPY_PATH` and `FAILED_TRACE_V004_DB_DOUBLE_BOOKING`) to generate public trace URLs.

## One-Click Cloud Deployment (Live Link)

The repo includes a `Dockerfile`, `.dockerignore`, `Procfile`, and `render.yaml` so you can deploy the FastAPI dashboard directly:

- **Render (Blueprint):** Push to GitHub → Render Dashboard → **New → Blueprint** → select `voice-ai-repair-agent` → **Apply**. Uses `Dockerfile` with health check `/healthz` and `LLM_PROVIDER=auto` (runs offline in `mock_offline` mode with zero paid API keys, and automatically switches to Gemini/OpenAI when you add `GEMINI_API_KEY` or `OPENAI_API_KEY` in Render's Environment tab). Add `LANGSMITH_API_KEY`, `POSTGRES_URL`, or `MONGO_URI` if desired.
- **Railway:** Create a new project from the GitHub repo; Railway auto-detects `Dockerfile` / `Procfile` and exposes `$PORT`.
- **Docker locally:** `docker build -t voice-ai-repair-agent . && docker run -p 8000:8000 voice-ai-repair-agent`

---

## Project Structure

```text
voice-ai-repair-agent/
├── app.py                          # FastAPI interactive demo dashboard API
├── main.py                         # Rich CLI (demo / test-cases / traces / interactive / serve)
├── docker-compose.yml              # Real PostgreSQL 16 + MongoDB 7 stack
├── requirements.txt
├── .env.example
├── data/
│   ├── mock_data.json              # 10 visits, 3 technicians, 4 waitlist, 3 slots (synthetic)
│   ├── finetuning_samples.jsonl    # 10 Hindi/Hinglish/English -> JSON training samples
│   └── knowledge_base/
│       └── faq_and_pricing.md      # Service FAQ & fixed routine price list (RAG source)
├── db/
│   ├── postgres/
│   │   ├── schema.sql              # Normalized schema + UNIQUE double-booking guards
│   │   └── queries.sql             # Demo SQL queries
│   └── mongodb/
│       ├── init.js                 # JSON Schema validator + indexes
│       └── queries.js              # Demo MongoDB queries
├── docs/
│   ├── flow_diagram.svg            # Vector LangGraph architecture diagram
│   ├── flow_diagram.md             # Mermaid flow diagram
│   ├── integration_design.html     # Print-ready 1-page integration blueprint
│   ├── integration_design.md       # Markdown version
│   ├── WALKTHROUGH.md              # Timestamped 3-minute walkthrough script
│   └── ARCHITECTURE_QA.md          # Architecture & technical Q&A
├── scripts/
│   ├── run_test_cases.py           # Isolated runner for all 8 core scenario test cases
│   └── run_langsmith_traces.py     # Emits 1 successful + 1 failed trace
├── src/
│   ├── config.py                   # Env & mode resolution
│   ├── schemas.py                  # Pydantic structured-output schemas
│   ├── campaign.py                 # 10-visit runner + priority waitlist promoter
│   ├── db/
│   │   ├── relational.py           # PostgreSQL live + SQLite schema mirror
│   │   └── document.py             # MongoDB live + local JSONL mirror
│   ├── llm/
│   │   ├── extractor.py            # LangChain prompt -> LLM -> Pydantic JSON
│   │   └── guardrails.py           # Safety/DND/override/ambiguity backstop
│   ├── rag/
│   │   └── faq_engine.py           # Hybrid TF-IDF RAG + abstention guard
│   └── graph/
│       ├── state.py                # LangGraph TypedDict state + reducers
│       └── workflow.py             # Compiled 6-node StateGraph
├── tests/
│   └── test_system.py              # End-to-end pytest verification suite
└── web/
    └── index.html                  # Sleek single-page demo dashboard
```

---

## Disclaimer
All customer names, phone numbers (`+91-90000000XX`), addresses, and visits are **100% synthetic mock data**. No real outbound calls are placed. Telephony integration notes (Twilio / Exotel) are provided solely in the integration design.
