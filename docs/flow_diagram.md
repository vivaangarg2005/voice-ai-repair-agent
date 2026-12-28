# LangGraph Multi-Agent Flow Diagram

Vector graphic version: [flow_diagram.svg](./flow_diagram.svg)

```mermaid
flowchart TD
    S([START]) --> C["1. calling_agent<br/>DND check • IVR 1/2/3<br/>Wrong key & No-answer retries"]

    C -->|"DND opt-out"| P["6. persist_session<br/>Save full MongoDB doc"]
    C -->|"Wrong key / No answer / Early P0"| H["5. human_handoff<br/>P0 Safety • P2 FAQ/Unclear<br/>P3 Callback/Conflict"]
    C -->|"DTMF 2 (Cancel)"| D["4. decision_agent<br/>Skill+Zone+Slot match<br/>UNIQUE slot lock • Waitlist fill"]
    C -->|"DTMF 1 or 3"| E["2. detail_agent<br/>LangChain structured JSON<br/>HI/Hinglish/EN + Safety backstop"]

    E -->|"Question asked"| R["3. rag_faq<br/>Hybrid TF-IDF FAQ & Price List"]
    E -->|"Clear details / Cancel override"| D
    E -->|"P0 safety / Vague slot"| H

    R -->|"Grounded answer found"| D
    R -->|"Unknown repair cost / Low score"| H

    D -->|"Slot full → alternatives"| H
    D -->|"Scheduled / Freed"| P
    H --> P
    P --> F([END])
```

## Routing Priorities (Safety First)
1. **DND check before dial** — Opted-out customers are never contacted again (`SKIPPED_DND`).
2. **P0 safety interrupt** — Burning smell, smoke, sparks, electric shock, or gas leak bypasses scheduling immediately with MCB power-off instructions.
3. **Intent override reconciliation** — Press `1`, then `"Actually, I will not be home"` overrides confirmation to `CANCELLED` and frees the slot.
4. **Honest RAG abstention** — Unlisted variable repair costs never produce guessed numbers; routed straight to `human_handoff` (`P2_FAQ_GAP`).
5. **DB-enforced conflict safety** — `UNIQUE (technician_id, visit_date, slot_code)` makes double-booking physically impossible.
