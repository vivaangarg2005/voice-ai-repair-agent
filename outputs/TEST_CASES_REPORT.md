# Test Cases Results Report (8 / 8 Required Scenarios)

**Summary:** 8 / 8 PASSED

| # | Scenario | Status | Outcome | Final Status | Human Handoff | Priority | One-Line Reason |
|---|---|---|---|---|---|---|---|
| 1 | Presses 7 | **PASS** | `WRONG_KEY` | `WRONG_KEY` | Yes | `P3_WRONG_KEY` | Repeated wrong key ('7'); saved response, freed slot, routed to human callback. |
| 2 | Does not answer | **PASS** | `NO_ANSWER` | `NO_ANSWER` | Yes | `P3_NO_ANSWER` | No answer after 2 attempts; saved response, freed slot, queued human callback. |
| 3 | Presses 1, then says 'Actually, I will not be home' | **PASS** | `OVERRIDE_CANCEL` | `CANCELLED` | No | `-` | Pressed 1 then cancelled ('not at home'); visit cancelled and slot freed for waitlist. |
| 4 | Says 'Come sometime after lunch, maybe' | **PASS** | `RESCHEDULE` | `HUMAN_HANDOFF_UNCLEAR` | Yes | `P2_UNCLEAR` | Ambiguous time preference (sometime after lunch, maybe); routed to human to confirm exact slot. |
| 5 | Asks for a slot that is already full | **PASS** | `RESCHEDULE` | `RESCHEDULE_NEEDED` | Yes | `P3_SLOT_CONFLICT` | Requested MORNING_09_12 is full for AC; offered alternatives (2 open) and routed to human without double-booking. |
| 6 | Reports a burning smell from the appliance | **PASS** | `CONFIRMED` | `HUMAN_HANDOFF_URGENT` | Yes | `P0_SAFETY` | P0 safety escalation: Burning smell reported from the appliance indicating potential fire or electrical hazard. Do not wait for routine slot. |
| 7 | Asks 'How much will the repair cost?' (unknown) | **PASS** | `CONFIRMED` | `HUMAN_HANDOFF_FAQ` | Yes | `P2_FAQ_GAP` | Asked repair cost not covered in KB; agent abstained honestly and escalated to human. |
| 8 | Says 'Do not call me again' | **PASS** | `DND_OPT_OUT` | `DND_OPT_OUT` | No | `-` | Customer requested Do-Not-Call; permanently suppressed and slot released. |

## Detailed Outputs & DB Verification

### Case 1: Presses 7
- **Input:** `{"visit_id": "V005", "dtmf_sequence": ["7", "7"], "customer_reply": ""}`
- **Agent Reply:** You pressed '7' (invalid option) twice. I am saving this response and connecting our support team to call you back and confirm your visit.
- **DB Verification:** Saved 2 WRONG_KEY rows (dtmf='7') in call_responses; human callback queued.

### Case 2: Does not answer
- **Input:** `{"visit_id": "V006", "dtmf_sequence": ["no_answer", "no_answer"], "customer_reply": ""}`
- **Agent Reply:** No answer after maximum retry attempts. Your slot is released per cutoff policy; a human coordinator will follow up by SMS/callback.
- **DB Verification:** Saved 2 NO_ANSWER rows; slot released per cutoff policy & SMS/callback queued.

### Case 3: Presses 1, then says 'Actually, I will not be home'
- **Input:** `{"visit_id": "V007", "dtmf_sequence": ["1"], "customer_reply": "Actually, I will not be home"}`
- **Agent Reply:** Thanks for letting me know right away! I have cancelled tomorrow's visit even though you pressed 1 earlier, so our technician won't travel unnecessarily. Your slot is now freed for another customer.
- **DB Verification:** Visit V007 status=CANCELLED; NOT present in final_schedule (slot freed for waitlist).

### Case 4: Says 'Come sometime after lunch, maybe'
- **Input:** `{"visit_id": "V008", "dtmf_sequence": ["3"], "customer_reply": "Come sometime after lunch, maybe"}`
- **Agent Reply:** Thanks! To avoid technician delay, I need an exact 3-hour slot (9-12 Morning, 12-3 Afternoon, or 3-6 Evening). I'm passing this to a human coordinator to confirm your exact time window.
- **DB Verification:** extracted_json.is_ambiguous=True, slot_code=None; held out of final_schedule.

### Case 5: Asks for a slot that is already full
- **Input:** `{"visit_id": "V001", "dtmf_sequence": ["3"], "customer_reply": "AC not cooling, Saket Metro Gate 2, 9 to 12 morning"}`
- **Agent Reply:** Sorry, all qualified AC technicians are already fully booked for 09:00 - 12:00. Available alternatives: AFTERNOON_12_15 (12:00 - 15:00, Rajesh Kumar), EVENING_15_18 (15:00 - 18:00, Rajesh Kumar). I'm passing this to our coordinator to lock your new slot.
- **DB Verification:** T1 & T3 MORNING_09_12 pre-booked -> conflict caught, 0 double-bookings, offered 2 open alternative slots.

### Case 6: Reports a burning smell from the appliance
- **Input:** `{"visit_id": "V009", "dtmf_sequence": ["1"], "customer_reply": "There is a burning smell coming from the fridge near Ayodhya Chowk"}`
- **Agent Reply:** SAFETY ALERT: Please turn off the appliance and switch off the main power MCB immediately (only if safe to touch). Do NOT turn it back on or try to repair it yourself. If you see active fire or gas smell, call 112 right away. I am escalating this to our emergency human specialist right now.
- **DB Verification:** P0_SAFETY alert saved; NOT booked in routine schedule; MongoDB routed_to_human=True.

### Case 7: Asks 'How much will the repair cost?' (unknown)
- **Input:** `{"visit_id": "V005", "dtmf_sequence": ["1"], "customer_reply": "How much will the repair cost?"}`
- **Agent Reply:** I don't know the exact repair cost because variable repair and spare-part estimates aren't in my fixed price list (final cost requires an on-site diagnosis). I'm passing your request to a human support specialist who will confirm the quote with you.
- **DB Verification:** RAG answered=False, citations=[]; honest abstention + human handoff.

### Case 8: Says 'Do not call me again'
- **Input:** `{"visit_id": "V010", "dtmf_sequence": ["2"], "customer_reply": "Do not call me again"}`
- **Agent Reply:** Understood. I have immediately added your number to our Do-Not-Call list. We will not call you again regarding this visit. Thank you.
- **DB Verification:** customers.dnd_opt_out=TRUE for C010; follow-up redial outcome='SKIPPED_DND' (permanently blocked).
