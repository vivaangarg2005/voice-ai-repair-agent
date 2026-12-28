# 20-Minute Technical Review Cheatsheet

Keep this open while preparing for your interview review — every question reviewers love to ask, with sharp, honest answers grounded in your actual code.

---

### 1. Why LangGraph instead of a simple LangChain chain or if/else script?
- A linear chain can't naturally express **stateful branching, early interrupts, and convergence**: e.g., DND stops before dialing, DTMF `2` skips detail collection straight to freeing a slot, questions branch into `rag_faq` and either return to scheduling or escalate to `human_handoff`, and *every* branch converges through `persist_session` so no transcript is ever dropped.
- LangGraph also gives typed `VoiceAgentState` with append-only reducers (`operator.add` on `transcript` & `agent_logs`) and first-class LangSmith span visualization.

### 2. Why combine LLM structured output WITH deterministic guardrails?
- **Defense in depth.** LLMs are great at free-form Hindi/Hinglish/English extraction (`"मेरे एसी से पानी टपक रहा है"` → structured JSON).
- But **non-negotiable safety and legal invariants** (burning smell / spark / gas leak, `"Do not call me again"`, Press 1 → `"Actually, I will not be home"`, vague `"after lunch, maybe"`) must have **0% miss rate** even if an LLM hallucinates, times out, or returns bad JSON. `apply_safety_backstop()` in `src/llm/guardrails.py` runs right after the LLM call.

### 3. Why PostgreSQL AND MongoDB? Why not put everything in one DB?
- **PostgreSQL (`db/postgres/schema.sql`):** ACID transactional invariants — relational JOINs across customers/technicians/slots/waitlist, `idempotency_key` deduplication for telephony webhooks, and **hard DB-level double-booking prevention** (`UNIQUE (technician_id, visit_date, slot_code)` + `UNIQUE (visit_id)`). Application-level checks alone fail under race conditions when two concurrent calls finish simultaneously.
- **MongoDB (`db/mongodb/init.js`):** Variable-shape, deeply nested operational records — transcripts vary from 2 turns (DND) to 6+ turns (reschedule + FAQ), RAG hits have variable citations, and agent logs evolve as prompts change. Storing one session per document avoids painful schema migrations and lets support desks query `{ routed_to_human: true }` via a compound index.

### 4. How did you prevent RAG from hallucinating repair prices (Case 7)?
- Two layers in `src/rag/faq_engine.py`:
  1. **Knowledge boundary separation:** `data/knowledge_base/faq_and_pricing.md` lists *fixed routine cleaning/inspection fees only* (e.g., AC general cleaning ₹499) and explicitly excludes variable spare-part/repair quotes.
  2. **Score threshold + scope abstention guard:** Hybrid word+char TF-IDF handles Hinglish fuzziness. If cosine score < `0.22` **OR** the query asks for a variable repair cost (`repair cost`, `compressor price`, `kitna kharcha`), the node **refuses to guess**, sets `answered=False`, says it doesn't know, and routes to `human_handoff` (`P2_FAQ_GAP`).

### 5. What if a customer presses `1` and THEN cancels (Case 3)?
- Notice in `calling_agent_node`, DTMF `1` writes `CONFIRMED` to `call_responses` (preserving full audit trail!) — it does **NOT** write to `final_schedule` yet.
- Scheduling happens *only* in `decision_agent_node` **after** `detail_agent` reconciles the full utterance. So when `"Actually, I will not be home"` arrives, `OVERRIDE_CANCEL` is logged, `visits.status` updates to `CANCELLED`, and the slot stays open for the waitlist — zero ghost bookings!

### 6. How do you guarantee the same technician slot cannot be booked twice?
- **Both** application filtering (`find_available_technician` excludes occupied pairs) **AND** physical database constraint `UNIQUE (technician_id, visit_date, slot_code)` in `final_schedule`.
- If two concurrent workers race for the same slot, the second `INSERT` fails atomically with `UniqueViolation` (`SlotConflictError`), rolls back, recomputes open alternatives, and escalates `P3_SLOT_CONFLICT` without double-booking.

### 7. What happens if PostgreSQL, MongoDB, or Gemini API goes down in production?
- **LLM down / malformed JSON:** Retry once → fallback to deterministic Hindi/EN guardrail extractor → circuit breaker opens to pure DTMF + human callback queue.
- **Duplicate Twilio/Exotel webhooks:** `call_responses.idempotency_key` ignores duplicates safely (`200 OK`).
- **Outbox pattern:** Booking status + outgoing events commit in one Postgres transaction so downstream booking platform never drifts.
- **DLQ:** Poison messages move to Dead-Letter Queue after 3 retries without blocking other calls.

### 8. Honest limitation check (shows maturity!)
- **TF-IDF vs Dense Embeddings:** For a small 7-section FAQ, hybrid word+char TF-IDF has zero cold-start latency, zero API cost, and handles Hinglish typos well. At 500+ FAQ docs, I would upgrade to multilingual dense embeddings (e.g., `text-embedding-004` / `bge-m3`) + reranker + pgvector/Qdrant, while keeping the exact same abstention interface.
- **Text simulation vs Live Voice:** Live Twilio/Exotel integration needs streaming STT (Deepgram/Sarvam AI for Indian accents & code-mixed Hinglish), barge-in handling, and TTS latency under ~1.2s p95 — documented in `docs/integration_design.html`.
- **SQLite/JSONL local mirror:** Used transparently by default so evaluators can run everything in 2 seconds without Docker; live Postgres 16 + MongoDB 7 boot cleanly via `docker compose up -d`.
