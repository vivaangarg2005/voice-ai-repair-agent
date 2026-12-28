# One-Page Integration Design (No Code)

> Open [integration_design.html](./integration_design.html) in a browser (or hit `http://127.0.0.1:8000/docs/integration` after `python main.py serve`) for the print-ready landscape PDF version!

## High-Level Architecture

```mermaid
flowchart LR
    BP["Booking Platform<br/>(CRM / Calendar / Waitlist)"] -->|"POST /v1/campaigns/confirm"| GW["API Gateway + SQS/Redis<br/>(Idempotency + DLQ)"]
    GW --> LG["Voice AI Orchestrator<br/>(LangGraph)"]
    LG <-->|"Twilio / Exotel<br/>Signed Webhooks + STT/TTS"| TEL["Customer Phone<br/>(Hindi / English)"]
    LG --> PG["PostgreSQL<br/>(Bookings, DND, UNIQUE Slot)"]
    LG --> MG["MongoDB<br/>(Transcripts, JSON, Logs)"]
    LG --> HD["Human Support Desk<br/>(P0 / P2 / P3 Queue)"]
    LG --> LS["LangSmith + Metrics<br/>+ PagerDuty"]
    PG -->|"Sync via Outbox"| BP
```

## 1. REST APIs

| Method & Path | Direction | Purpose | Key Contract |
|---|---|---|---|
| `POST /v1/campaigns/confirm` | Platform → Voice AI | Queue T-1 confirmation batch | `Idempotency-Key` header, `202 Accepted` |
| `GET /v1/schedules/{date}` | Platform ← Voice AI | Pull final locked technician schedule | Grouped by `technician_id`, `slot_code` |
| `POST /v1/slots/lock` | Internal / Platform | Reserve technician slot atomically | `409 Conflict` + alternative slots on collision |
| `POST /v1/handoffs/{id}/resolve` | Support Desk → Platform | Close P0/P2/P3 human ticket | Updates Postgres + notifies customer via SMS |
| `PUT /v1/customers/{id}/dnd` | Bidirectional | Global Do-Not-Call opt-out sync | Checked before every outbound dial |

## 2. Webhooks

- `POST /wh/telephony/call-status` — Handles `ringing`, `completed`, `no-answer`, `busy`, `failed`.
- `POST /wh/telephony/dtmf` — Captures keys (`1`, `2`, `3`, wrong key `7`), idempotently persists to `call_responses`, returns next prompt.
- `POST /wh/telephony/transcript` — Receives finalized Hindi/English STT transcript → triggers `detail_agent` + safety/DND backstop.
- `POST /wh/booking/visit-cancelled` — External app cancel immediately triggers waitlist promotion.
- **Security:** HMAC-SHA256 `X-Signature` validation, 5-minute timestamp skew guard, and `event_id` deduplication.

## 3. Database Tables & Dual-DB Boundary

- **PostgreSQL (ACID System of Record):** `customers` (`dnd_opt_out`), `technicians` (`skills_json`, zone), `time_slots`, `visits`, `waitlist` (`priority_rank`), `call_responses` (unique `idempotency_key`), `final_schedule` (`UNIQUE (technician_id, visit_date, slot_code)`), and `event_outbox`.
- **MongoDB (Flexible Document Store):** `call_sessions` holding variable-length transcripts, `extracted_json`, `rag_interactions`, `agent_logs`, and `routed_to_human` index (`{ routed_to_human: 1, handoff_priority: 1, created_at: -1 }`).

## 4. Failure Handling

| Failure | Handling |
|---|---|
| Double-booking race | Postgres `UNIQUE` constraint blocks duplicate → rollback → offer alternatives → `P3_SLOT_CONFLICT` handoff |
| Carrier timeout / no answer | Exponential backoff retries (max 2 in 09:00–20:00 IST) → SMS confirmation link → release at cutoff |
| LLM timeout / bad JSON | 1 retry → deterministic Hindi/EN guardrail extractor → circuit breaker opens to DTMF + human queue |
| Duplicate webhook | `idempotency_key` deduplication returns `200 OK` with no double-side-effect |
| Unknown FAQ / repair cost | Hard RAG abstention — refuses to guess price, escalates `P2_FAQ_GAP` |
| Poison message | Routed to SQS/Redis DLQ after 3 attempts + PagerDuty alert |

## 5. Compliance & SLOs

- **Turn latency:** < 1.2s p95 (STT ~300ms, LLM+RAG ~550ms, TTS ~250ms, DB ~50ms).
- **TRAI / DND:** Opt-out checked before every dial; calls restricted to 09:00–20:00 IST.
- **Privacy:** PII redacted in traces/logs; TLS 1.3 + AES-256 at rest; 30-day audio retention.
- **Correlation:** One `session_id` links Twilio Call SID, Postgres rows, MongoDB document, and LangSmith trace URL.
