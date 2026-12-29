# 3-Minute Walkthrough Script

Record your screen at 1080p with **terminal + browser (`http://127.0.0.1:8000`)** open. Start the server beforehand with `python main.py serve`.

---

### **0:00 – 0:25 | Intro & Architecture**
- Show `docs/flow_diagram.svg` (or open `/docs/flow-diagram.svg`).
- **Say:** *"Hi, I built the HomeCare Voice AI Repair Agent using LangGraph, LangChain structured output, hybrid RAG, PostgreSQL, MongoDB, and LangSmith. It handles 10 tomorrow's visits, 3 skilled technicians, and a 4-customer waitlist in Hindi, Hinglish, and English."*

### **0:25 – 0:55 | Full 10-Visit Campaign & Waitlist Promotion**
- Switch to the dashboard (`/`) and click **"Run 10-Visit Campaign + Waitlist"**.
- Point out KPI cards (Booked Visits = 10, Final Scheduled, Waitlist Promoted, Human Handoffs, DND Opt-Outs).
- **Say:** *"Cancelled, overridden, no-answer, wrong-key, urgent, and DND visits release their slots cleanly, and our decision agent promotes matching waitlist customers by skill, zone, slot, and priority — with a one-line reason for every choice."*

### **0:55 – 1:30 | Databases & Double-Booking Guard**
- Point to **"Tomorrow's Schedule by Technician (PostgreSQL)"** and briefly mention the `UNIQUE (technician_id, visit_date, slot_code)` constraint.
- Click **"Test Double-Booking Guard"** and show the green `BLOCKED` toast!
- Scroll to **"MongoDB Query — Cases Sent to a Human"** and the **"Sample Saved MongoDB Document (V001)"**.
- **Say:** *"Relational scheduling state lives in PostgreSQL for ACID locks and zero double-booking. Variable-length transcripts, extracted JSON, RAG hits, and agent logs live in MongoDB, indexed by `routed_to_human`."*

### **1:30 – 2:15 | Live Simulator + All 8 Test Cases**
- Click the **"Case 6: Burning Smell"** preset → click **Simulate** → show instant `P0_SAFETY` MCB/112 alert!
- Click **"Case 7: Unknown Cost"** → show honest RAG abstention (`"I don't know the exact repair cost..."`) + `P2_FAQ_GAP` human handoff!
- Click **"Run All 8 Test Cases"** button → show the **`8 / 8 PASSED`** green table covering Press 7, No Answer, Press 1 then Cancel, Vague `"after lunch, maybe"`, Slot Full, Burning Smell, Unknown Cost, and DND `"Do not call me again"`.

### **2:15 – 2:40 | LangSmith Traces & JSONL Samples**
- Briefly open `outputs/traces/successful_trace.json` and `failed_trace.json` (or your live shared LangSmith URLs!).
- Mention `data/finetuning_samples.jsonl` (10 validated Hindi/Devanagari, Hinglish, and English samples).
- **Say:** *"Here is one successful trace (`V001` Hinglish + RAG FAQ + scheduled) and one controlled failed trace (`SlotConflictError` caught by the DB unique constraint)."*

### **2:40 – 3:00 | 1-Page Integration Design Wrap-Up**
- Open `/docs/integration` (`docs/integration_design.html`).
- **Say:** *"Finally, here's the one-page no-code integration blueprint connecting to an existing booking platform via REST APIs, HMAC-signed Twilio/Exotel webhooks, outbox sync, DLQ/circuit-breaker failure handling, and TRAI/DND compliance. Thanks!"*
