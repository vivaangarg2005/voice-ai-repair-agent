"""LangGraph orchestration connecting Calling, Detail, RAG, Decision, and Human Handoff agents."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from src.config import Settings
from src.db.document import DocumentStore
from src.db.relational import RelationalStore, SlotConflictError
from src.graph.state import VoiceAgentState
from src.llm.extractor import DetailExtractor
from src.llm.guardrails import check_dnd, check_safety_urgent, detect_language
from src.rag.faq_engine import FAQEngine
from src.schemas import SLOT_LABELS

IVR_PROMPT = (
    "Hello {name}, this is HomeCare Appliances calling about your {appliance} visit tomorrow ({date}). "
    "Press 1 to confirm tomorrow's visit, 2 to cancel, 3 to reschedule."
)

SAFETY_INSTRUCTION = (
    "SAFETY ALERT: Please turn off the appliance and switch off the main power MCB immediately "
    "(only if safe to touch). Do NOT turn it back on or try to repair it yourself. "
    "If you see active fire or gas smell, call 112 right away. "
    "I am escalating this to our emergency human specialist right now."
)


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(agent: str, event: str, detail: str) -> dict[str, Any]:
    return {"timestamp": _ts(), "agent": agent, "event": event, "detail": detail}


def _turn(speaker: str, text: str, meta: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    item: dict[str, Any] = {"timestamp": _ts(), "speaker": speaker, "text": text}
    if meta:
        item["meta"] = meta
    return item


class RepairVoiceGraph:
    """Encapsulates the compiled LangGraph workflow and its backing stores/engines."""

    def __init__(
        self,
        *,
        settings: Settings,
        relational_store: RelationalStore,
        document_store: DocumentStore,
        faq_engine: FAQEngine,
        extractor: DetailExtractor,
    ) -> None:
        self.settings = settings
        self.db = relational_store
        self.mongo = document_store
        self.faq = faq_engine
        self.extractor = extractor
        self.graph = self._compile()

    def _compile(self):
        builder = StateGraph(VoiceAgentState)

        builder.add_node("calling_agent", self.calling_agent_node)
        builder.add_node("detail_agent", self.detail_agent_node)
        builder.add_node("rag_faq", self.rag_faq_node)
        builder.add_node("decision_agent", self.decision_agent_node)
        builder.add_node("human_handoff", self.human_handoff_node)
        builder.add_node("persist_session", self.persist_session_node)

        builder.add_edge(START, "calling_agent")

        builder.add_conditional_edges(
            "calling_agent",
            self._route_after_calling,
            {
                "detail_agent": "detail_agent",
                "decision_agent": "decision_agent",
                "human_handoff": "human_handoff",
                "persist_session": "persist_session",
            },
        )

        builder.add_conditional_edges(
            "detail_agent",
            self._route_after_detail,
            {
                "rag_faq": "rag_faq",
                "decision_agent": "decision_agent",
                "human_handoff": "human_handoff",
            },
        )

        builder.add_conditional_edges(
            "rag_faq",
            self._route_after_rag,
            {
                "decision_agent": "decision_agent",
                "human_handoff": "human_handoff",
            },
        )

        builder.add_conditional_edges(
            "decision_agent",
            self._route_after_decision,
            {
                "human_handoff": "human_handoff",
                "persist_session": "persist_session",
            },
        )

        builder.add_edge("human_handoff", "persist_session")
        builder.add_edge("persist_session", END)

        return builder.compile()

    # ── Routing predicates ────────────────────────────────────────────────
    @staticmethod
    def _route_after_calling(state: VoiceAgentState) -> str:
        return state.get("next_route", "persist_session")

    @staticmethod
    def _route_after_detail(state: VoiceAgentState) -> str:
        return state.get("next_route", "decision_agent")

    @staticmethod
    def _route_after_rag(state: VoiceAgentState) -> str:
        return state.get("next_route", "decision_agent")

    @staticmethod
    def _route_after_decision(state: VoiceAgentState) -> str:
        return state.get("next_route", "persist_session")

    # ── Node 1: Calling Agent ─────────────────────────────────────────────
    def calling_agent_node(self, state: VoiceAgentState) -> dict[str, Any]:
        session_id = state["session_id"]
        visit_id = state["visit_id"]
        customer_id = state["customer_id"]
        customer_name = state["customer_name"]
        appliance = state["appliance_type"]
        visit_date = state["visit_date"]
        raw_reply = (state.get("customer_reply") or "").strip()

        transcript: list[dict[str, Any]] = []
        logs: list[dict[str, Any]] = []

        # Helper to trigger P0 safety interrupt cleanly when detail_agent won't run
        def _safety_interrupt_response(
            dtmf_digit: Optional[str],
            attempt_num: int,
            hazard_reason: str,
        ) -> dict[str, Any]:
            lang = detect_language(raw_reply)
            transcript.append(_turn("customer", raw_reply, {"stage": "early_safety"}))
            transcript.append(_turn("agent", SAFETY_INSTRUCTION, {"stage": "safety_alert", "priority": "P0_SAFETY"}))
            self.db.release_schedule_slot(visit_id)
            if check_dnd(raw_reply):
                self.db.mark_customer_dnd(customer_id, reason=f"Customer requested DND alongside safety alert: '{raw_reply}'")
            self.db.record_call_response(
                session_id=session_id,
                visit_id=visit_id,
                customer_id=customer_id,
                attempt_number=attempt_num,
                dtmf_digit=dtmf_digit,
                response_type="SAFETY_ALERT",
                agent_reply=SAFETY_INSTRUCTION,
                customer_utterance=raw_reply,
                language_detected=lang,
                idempotency_key=f"{session_id}:att{attempt_num}:safety",
            )
            logs.append(_log("calling_agent", "safety_interrupt", hazard_reason))
            return {
                "call_outcome": "URGENT_SAFETY",
                "attempts_used": attempt_num,
                "language_detected": lang,
                "dnd_opt_out": check_dnd(raw_reply),
                "routed_to_human": True,
                "handoff_priority": "P0_SAFETY",
                "handoff_reason": hazard_reason,
                "final_status": "HUMAN_HANDOFF_URGENT",
                "final_customer_message": SAFETY_INSTRUCTION,
                "one_line_reason": f"P0 safety escalation: {hazard_reason.rstrip('.')}. Do not wait for routine slot.",
                "next_route": "human_handoff",
                "transcript": transcript,
                "agent_logs": logs,
            }

        # Compliance check BEFORE dialing: never call a DND-opted-out customer
        if self.db.is_customer_dnd(customer_id):
            msg = "Call suppressed: customer is on the Do-Not-Call (DND) list."
            self.db.release_schedule_slot(visit_id)
            self.db.update_visit_status(visit_id, status="DND_OPT_OUT", needs_human_review=False, priority="NORMAL")
            self.db.record_call_response(
                session_id=session_id,
                visit_id=visit_id,
                customer_id=customer_id,
                attempt_number=1,
                dtmf_digit=None,
                response_type="SKIPPED_DND",
                agent_reply=msg,
                idempotency_key=f"{session_id}:dnd_skip",
            )
            logs.append(_log("calling_agent", "dnd_suppressed", msg))
            return {
                "call_outcome": "SKIPPED_DND",
                "final_status": "DND_OPT_OUT",
                "dnd_opt_out": True,
                "routed_to_human": False,
                "one_line_reason": "Skipped call because customer previously opted out (DND).",
                "final_customer_message": msg,
                "next_route": "persist_session",
                "transcript": transcript,
                "agent_logs": logs,
            }

        dtmf_seq = [str(x).strip().lower() for x in (state.get("dtmf_sequence") or [])]
        raw_first_key = dtmf_seq[0] if dtmf_seq else None
        clean_first_digit = raw_first_key if raw_first_key and raw_first_key not in ("no_answer", "timeout", "none", "") else None

        # Utterance-level immediate safety check when DTMF won't reach detail_agent (no DTMF)
        if not dtmf_seq:
            early_hazard = check_safety_urgent(raw_reply)
            if early_hazard:
                prompt = IVR_PROMPT.format(name=customer_name, appliance=appliance, date=visit_date)
                transcript.append(_turn("agent", prompt, {"stage": "ivr_greeting"}))
                return _safety_interrupt_response(None, 1, early_hazard)

        # Utterance-level immediate DND check (e.g., Case 8 said straight away)
        if check_dnd(raw_reply):
            early_hazard = check_safety_urgent(raw_reply)
            if early_hazard:
                prompt = IVR_PROMPT.format(name=customer_name, appliance=appliance, date=visit_date)
                transcript.append(_turn("agent", prompt, {"stage": "ivr_greeting"}))
                return _safety_interrupt_response(clean_first_digit, 1, early_hazard)
            prompt = IVR_PROMPT.format(name=customer_name, appliance=appliance, date=visit_date)
            transcript.append(_turn("agent", prompt, {"stage": "ivr_greeting"}))
            transcript.append(_turn("customer", raw_reply, {"stage": "immediate_dnd"}))
            self.db.release_schedule_slot(visit_id)
            self.db.mark_customer_dnd(customer_id, reason=f"Customer requested DND: '{raw_reply}'")
            reply = (
                "Understood. I have immediately added your number to our Do-Not-Call list. "
                "We will not call you again regarding this visit. Thank you."
            )
            transcript.append(_turn("agent", reply, {"stage": "dnd_confirm"}))
            lang = detect_language(raw_reply)
            self.db.record_call_response(
                session_id=session_id,
                visit_id=visit_id,
                customer_id=customer_id,
                attempt_number=1,
                dtmf_digit=clean_first_digit,
                response_type="DND_OPT_OUT",
                agent_reply=reply,
                customer_utterance=raw_reply,
                language_detected=lang,
                idempotency_key=f"{session_id}:att1:dnd",
            )
            self.db.update_visit_status(visit_id, status="DND_OPT_OUT", needs_human_review=False, priority="NORMAL")
            logs.append(_log("calling_agent", "dnd_opt_out", "Set dnd_opt_out=TRUE in DB; suppressed all retries."))
            return {
                "call_outcome": "DND_OPT_OUT",
                "dnd_opt_out": True,
                "final_status": "DND_OPT_OUT",
                "routed_to_human": False,
                "attempts_used": 1,
                "language_detected": lang,
                "one_line_reason": "Customer requested Do-Not-Call; permanently suppressed and slot released.",
                "final_customer_message": reply,
                "next_route": "persist_session",
                "transcript": transcript,
                "agent_logs": logs,
            }

        if not dtmf_seq:
            dtmf_seq = ["no_answer"]

        prompt = IVR_PROMPT.format(name=customer_name, appliance=appliance, date=visit_date)
        transcript.append(_turn("agent", prompt, {"stage": "ivr_greeting"}))

        wrong_count = 0
        no_answer_count = 0
        attempts = 0

        for idx, raw_key in enumerate(dtmf_seq, start=1):
            attempts = idx
            if raw_key == "1":
                reply = (
                    "Thank you for confirming tomorrow's visit! "
                    "Please briefly tell me the appliance problem, a nearby address landmark, "
                    "and confirm your preferred time slot (Hindi or English is fine)."
                )
                self.db.record_call_response(
                    session_id=session_id,
                    visit_id=visit_id,
                    customer_id=customer_id,
                    attempt_number=idx,
                    dtmf_digit="1",
                    response_type="CONFIRMED",
                    agent_reply=reply,
                    idempotency_key=f"{session_id}:att{idx}:1",
                )
                transcript.append(_turn("customer", "Pressed 1 (Confirm)", {"dtmf": "1"}))
                transcript.append(_turn("agent", reply, {"stage": "follow_up_prompt"}))
                logs.append(_log("calling_agent", "dtmf_confirm", f"Attempt {idx}: pressed 1 -> routing to detail_agent."))
                return {
                    "call_outcome": "CONFIRMED",
                    "dtmf_intent": "CONFIRM",
                    "attempts_used": attempts,
                    "next_route": "detail_agent",
                    "transcript": transcript,
                    "agent_logs": logs,
                }

            if raw_key == "2":
                # Safety check: pressing 2 while reporting burning smell/smoke MUST still trigger P0 safety!
                cancel_hazard = check_safety_urgent(raw_reply)
                if cancel_hazard:
                    self.db.record_call_response(
                        session_id=session_id,
                        visit_id=visit_id,
                        customer_id=customer_id,
                        attempt_number=idx,
                        dtmf_digit="2",
                        response_type="CANCELLED",
                        agent_reply="Escalating immediately due to reported safety hazard.",
                        customer_utterance=raw_reply,
                        language_detected=detect_language(raw_reply),
                        idempotency_key=f"{session_id}:att{idx}:2",
                    )
                    transcript.append(_turn("customer", f"Pressed 2 (Cancel) — {raw_reply}", {"dtmf": "2"}))
                    return _safety_interrupt_response("2", idx + 1, cancel_hazard)

                # Conflict guard: customer pressed 2 by mistake while verbally saying "do not cancel"
                if re.search(r"\b(?:do\s+not|don'?t)\s+cancel\b|\bcancel\s+mat\s+kar", raw_reply, re.IGNORECASE):
                    lang = detect_language(raw_reply)
                    msg = (
                        "You pressed 2 (Cancel), but your message asks NOT to cancel. "
                        "I haven't cancelled your visit yet — routing to a human coordinator to confirm safely."
                    )
                    self.db.record_call_response(
                        session_id=session_id,
                        visit_id=visit_id,
                        customer_id=customer_id,
                        attempt_number=idx,
                        dtmf_digit="2",
                        response_type="CANCELLED",
                        agent_reply=msg,
                        customer_utterance=raw_reply,
                        language_detected=lang,
                        idempotency_key=f"{session_id}:att{idx}:2",
                    )
                    transcript.append(_turn("customer", f"Pressed 2 (Cancel) — {raw_reply}", {"dtmf": "2"}))
                    transcript.append(_turn("agent", msg, {"stage": "dtmf_text_conflict"}))
                    logs.append(_log("calling_agent", "dtmf_text_conflict", "DTMF 2 contradicted by 'do not cancel' text; held for human."))
                    return {
                        "call_outcome": "CANCELLED",
                        "dtmf_intent": "UNCLEAR",
                        "language_detected": lang,
                        "attempts_used": attempts,
                        "routed_to_human": True,
                        "handoff_priority": "P2_UNCLEAR",
                        "handoff_reason": "DTMF 2 (Cancel) contradicted verbal 'do not cancel' request.",
                        "final_status": "HUMAN_HANDOFF_UNCLEAR",
                        "final_customer_message": msg,
                        "one_line_reason": "DTMF 2 conflicted with 'do not cancel' message; paused cancellation for human check.",
                        "next_route": "human_handoff",
                        "transcript": transcript,
                        "agent_logs": logs,
                    }

                reply = (
                    "Got it, I have cancelled tomorrow's repair visit with no cancellation fee. "
                    "Your slot will be freed for another customer. Call us anytime to rebook."
                )
                self.db.record_call_response(
                    session_id=session_id,
                    visit_id=visit_id,
                    customer_id=customer_id,
                    attempt_number=idx,
                    dtmf_digit="2",
                    response_type="CANCELLED",
                    agent_reply=reply,
                    customer_utterance=raw_reply,
                    language_detected=detect_language(raw_reply),
                    idempotency_key=f"{session_id}:att{idx}:2",
                )
                transcript.append(_turn("customer", f"Pressed 2 (Cancel){' — ' + raw_reply if raw_reply else ''}", {"dtmf": "2"}))
                transcript.append(_turn("agent", reply, {"stage": "cancel_confirm"}))
                logs.append(_log("calling_agent", "dtmf_cancel", f"Attempt {idx}: pressed 2 -> routing to decision_agent to free slot."))
                lang = detect_language(raw_reply)
                return {
                    "call_outcome": "CANCELLED",
                    "dtmf_intent": "CANCEL",
                    "language_detected": lang,
                    "attempts_used": attempts,
                    "final_customer_message": reply,
                    "next_route": "decision_agent",
                    "transcript": transcript,
                    "agent_logs": logs,
                }

            if raw_key == "3":
                reply = (
                    "Sure, let's reschedule your visit. Please share the appliance problem, "
                    "a nearby landmark, and your preferred slot: Morning (9-12), Afternoon (12-3), "
                    "or Evening (3-6) — in Hindi or English."
                )
                self.db.record_call_response(
                    session_id=session_id,
                    visit_id=visit_id,
                    customer_id=customer_id,
                    attempt_number=idx,
                    dtmf_digit="3",
                    response_type="RESCHEDULE",
                    agent_reply=reply,
                    idempotency_key=f"{session_id}:att{idx}:3",
                )
                transcript.append(_turn("customer", "Pressed 3 (Reschedule)", {"dtmf": "3"}))
                transcript.append(_turn("agent", reply, {"stage": "reschedule_prompt"}))
                logs.append(_log("calling_agent", "dtmf_reschedule", f"Attempt {idx}: pressed 3 -> routing to detail_agent."))
                return {
                    "call_outcome": "RESCHEDULE",
                    "dtmf_intent": "RESCHEDULE",
                    "attempts_used": attempts,
                    "next_route": "detail_agent",
                    "transcript": transcript,
                    "agent_logs": logs,
                }

            if raw_key in ("no_answer", "timeout", "none", ""):
                no_answer_count += 1
                is_last = idx == len(dtmf_seq) or no_answer_count >= self.settings.max_no_answer_retries
                reply = (
                    "No answer on this call attempt. We will send an SMS confirmation reminder "
                    "and hold your slot until cutoff before reassigning it."
                    if not is_last
                    else "No answer after maximum retry attempts. Your slot is released per cutoff policy; "
                    "a human coordinator will follow up by SMS/callback."
                )
                self.db.record_call_response(
                    session_id=session_id,
                    visit_id=visit_id,
                    customer_id=customer_id,
                    attempt_number=idx,
                    dtmf_digit=None,
                    response_type="NO_ANSWER",
                    agent_reply=reply,
                    idempotency_key=f"{session_id}:att{idx}:no_answer",
                )
                transcript.append(_turn("customer", f"[No answer / Ring timeout — attempt {idx}]", {"dtmf": None}))
                transcript.append(_turn("agent", reply, {"stage": "no_answer_policy"}))
                logs.append(_log("calling_agent", "no_answer", f"Attempt {idx}: no answer saved to DB."))
                if is_last:
                    hazard = check_safety_urgent(raw_reply)
                    if hazard:
                        return _safety_interrupt_response(None, attempts + 1, hazard)
                    self.db.release_schedule_slot(visit_id)
                    return {
                        "call_outcome": "NO_ANSWER",
                        "dtmf_intent": "NO_ANSWER",
                        "attempts_used": attempts,
                        "routed_to_human": True,
                        "handoff_priority": "P3_NO_ANSWER",
                        "handoff_reason": f"Customer did not answer after {attempts} attempts; slot released & queued for SMS/callback.",
                        "final_customer_message": reply,
                        "one_line_reason": f"No answer after {attempts} attempts; saved response, freed slot, queued human callback.",
                        "next_route": "human_handoff",
                        "transcript": transcript,
                        "agent_logs": logs,
                    }
            else:
                wrong_count += 1
                is_last = idx == len(dtmf_seq) or wrong_count >= self.settings.max_wrong_key_retries
                times_word = "once" if wrong_count == 1 else ("twice" if wrong_count == 2 else f"{wrong_count} times")
                reply = (
                    f"Sorry, '{raw_key}' is not a valid option. Please press 1 to confirm, 2 to cancel, or 3 to reschedule."
                    if not is_last
                    else f"You pressed '{raw_key}' (invalid option) {times_word}. I am saving this response and connecting "
                    "our support team to call you back and confirm your visit."
                )
                self.db.record_call_response(
                    session_id=session_id,
                    visit_id=visit_id,
                    customer_id=customer_id,
                    attempt_number=idx,
                    dtmf_digit=raw_key,
                    response_type="WRONG_KEY",
                    agent_reply=reply,
                    idempotency_key=f"{session_id}:att{idx}:wrong:{raw_key}",
                )
                transcript.append(_turn("customer", f"Pressed {raw_key} (Invalid key)", {"dtmf": raw_key}))
                transcript.append(_turn("agent", reply, {"stage": "wrong_key_reprompt"}))
                logs.append(_log("calling_agent", "wrong_key", f"Attempt {idx}: invalid digit '{raw_key}' saved to DB."))
                if is_last:
                    hazard = check_safety_urgent(raw_reply)
                    if hazard:
                        return _safety_interrupt_response(raw_key, attempts + 1, hazard)
                    self.db.release_schedule_slot(visit_id)
                    return {
                        "call_outcome": "WRONG_KEY",
                        "dtmf_intent": "WRONG_KEY",
                        "attempts_used": attempts,
                        "routed_to_human": True,
                        "handoff_priority": "P3_WRONG_KEY",
                        "handoff_reason": f"Invalid DTMF key '{raw_key}' repeated {wrong_count}x; queued for human callback.",
                        "final_customer_message": reply,
                        "one_line_reason": f"Invalid key ('{raw_key}', {times_word}); saved response, freed slot, routed to human callback.",
                        "next_route": "human_handoff",
                        "transcript": transcript,
                        "agent_logs": logs,
                    }

        # Fallback safeguard
        self.db.release_schedule_slot(visit_id)
        return {
            "call_outcome": "NO_ANSWER",
            "final_status": "NO_ANSWER",
            "language_detected": detect_language(raw_reply),
            "next_route": "human_handoff",
            "routed_to_human": True,
            "handoff_priority": "P3_NO_ANSWER",
            "handoff_reason": "Call ended without valid confirmation.",
            "one_line_reason": "Call ended without valid response; routed to human follow-up.",
            "transcript": transcript,
            "agent_logs": logs,
        }

    # ── Node 2: Detail Agent (LangChain + Structured JSON + Safety Backstop) ─
    def detail_agent_node(self, state: VoiceAgentState) -> dict[str, Any]:
        raw_reply = (state.get("customer_reply") or "").strip()
        # Pressing 3 (Reschedule) without saying a new slot must NOT silently rebook the old slot
        if state.get("dtmf_intent") == "RESCHEDULE" and not raw_reply and state.get("force_failure") != "llm_parse_error":
            clarify_msg = (
                "I didn't catch your preferred new time slot. Please share a 3-hour window "
                "(9-12 Morning, 12-3 Afternoon, or 3-6 Evening). I'm passing this to a human coordinator to reschedule you."
            )
            return {
                "extracted_json": None,
                "language_detected": "en",
                "routed_to_human": True,
                "handoff_priority": "P2_UNCLEAR",
                "handoff_reason": "Customer requested reschedule (DTMF 3) without providing a preferred new time slot.",
                "final_status": "HUMAN_HANDOFF_UNCLEAR",
                "final_customer_message": clarify_msg,
                "one_line_reason": "Pressed 3 to reschedule but provided no new slot; routed to human to confirm time window.",
                "next_route": "human_handoff",
                "transcript": [_turn("agent", clarify_msg, {"stage": "empty_reschedule_handoff"})],
                "agent_logs": [_log("detail_agent", "empty_reschedule", "DTMF 3 received with empty follow-up reply.")],
            }

        transcript = [_turn("customer", raw_reply, {"stage": "detail_reply"})] if raw_reply else []
        force_parse_error = state.get("force_failure") == "llm_parse_error"

        details, exec_mode = self.extractor.extract(
            customer_reply=raw_reply,
            appliance_type=state.get("appliance_type"),
            dtmf_intent=state.get("dtmf_intent", "CONFIRM"),
            force_parse_error=force_parse_error,
        )
        extracted = details.model_dump()
        logs = [
            _log(
                "detail_agent",
                "structured_extraction",
                f"Mode={exec_mode} | lang={details.language_detected} | intent={details.customer_intent} | slot={details.slot_code} | ambiguous={details.is_ambiguous} | urgent={details.is_urgent}",
            )
        ]

        # Priority 1: Safety / burning smell / sparks / electric shock (Case 6) — always beats DND/cancel
        if details.is_urgent or details.customer_intent == "URGENT_SAFETY":
            reason = details.urgency_reason or "Customer reported an urgent appliance safety hazard."
            self.db.release_schedule_slot(state["visit_id"])
            if details.dnd_requested:
                self.db.mark_customer_dnd(state["customer_id"], reason=f"Opt-out alongside safety alert: '{raw_reply}'")
            self.db.record_call_response(
                session_id=state["session_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_number=state.get("attempts_used", 1) + 1,
                dtmf_digit=None,
                response_type="SAFETY_ALERT",
                agent_reply=SAFETY_INSTRUCTION,
                customer_utterance=raw_reply,
                language_detected=details.language_detected,
                idempotency_key=f"{state['session_id']}:detail:safety",
            )
            transcript.append(_turn("agent", SAFETY_INSTRUCTION, {"stage": "safety_alert", "priority": "P0_SAFETY"}))
            logs.append(_log("detail_agent", "p0_safety_trigger", reason))
            return {
                "extracted_json": extracted,
                "language_detected": details.language_detected,
                "llm_mode": exec_mode,
                "dnd_opt_out": bool(details.dnd_requested),
                "routed_to_human": True,
                "handoff_priority": "P0_SAFETY",
                "handoff_reason": reason,
                "final_status": "HUMAN_HANDOFF_URGENT",
                "final_customer_message": SAFETY_INSTRUCTION,
                "one_line_reason": f"P0 safety escalation: {reason.rstrip('.')}. Do not wait for routine slot.",
                "next_route": "human_handoff",
                "transcript": transcript,
                "agent_logs": logs,
            }

        # Priority 2: DND opt-out during follow-up (e.g., paraphrased opt-out caught by LLM)
        if details.dnd_requested or details.customer_intent == "DND_OPT_OUT":
            self.db.release_schedule_slot(state["visit_id"])
            self.db.mark_customer_dnd(state["customer_id"], reason=f"Opt-out during follow-up: '{raw_reply}'")
            msg = "Understood. I've marked your number as Do-Not-Call and we will never call you again about this visit."
            self.db.record_call_response(
                session_id=state["session_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_number=state.get("attempts_used", 1) + 1,
                dtmf_digit=None,
                response_type="DND_OPT_OUT",
                agent_reply=msg,
                customer_utterance=raw_reply,
                language_detected=details.language_detected,
                idempotency_key=f"{state['session_id']}:detail:dnd",
            )
            transcript.append(_turn("agent", msg, {"stage": "dnd_followup"}))
            return {
                "extracted_json": extracted,
                "language_detected": details.language_detected,
                "llm_mode": exec_mode,
                "dnd_opt_out": True,
                "call_outcome": "DND_OPT_OUT",
                "next_route": "decision_agent",
                "final_customer_message": msg,
                "transcript": transcript,
                "agent_logs": logs,
            }

        # Priority 3: Mid-call intent override (Case 3: Press 1 -> "Actually, I will not be home")
        if details.customer_intent == "CANCEL" and state.get("call_outcome") in ("CONFIRMED", "RESCHEDULE"):
            override_msg = (
                "Thanks for letting me know right away! I have cancelled tomorrow's visit "
                "even though you pressed 1 earlier, so our technician won't travel unnecessarily. "
                "Your slot is now freed for another customer."
            )
            rag_records: list[dict[str, Any]] = []
            if details.customer_question:
                rag_res = self.faq.answer(details.customer_question)
                rag_records.append(rag_res.model_dump())
                if rag_res.answered:
                    override_msg = f"{override_msg} | {rag_res.answer}"
                    transcript.append(_turn("agent", rag_res.answer, {"stage": "rag_answer", "answered": True, "citations": rag_res.citations}))
            self.db.record_call_response(
                session_id=state["session_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_number=state.get("attempts_used", 1) + 1,
                dtmf_digit=None,
                response_type="OVERRIDE_CANCEL",
                agent_reply=override_msg,
                customer_utterance=raw_reply,
                language_detected=details.language_detected,
                idempotency_key=f"{state['session_id']}:detail:override_cancel",
            )
            transcript.append(_turn("agent", override_msg, {"stage": "intent_override_cancel"}))
            logs.append(_log("detail_agent", "override_detected", "Customer pressed 1 then cancelled; overriding to CANCELLED."))
            return {
                "extracted_json": extracted,
                "language_detected": details.language_detected,
                "llm_mode": exec_mode,
                "rag_interactions": rag_records,
                "call_outcome": "OVERRIDE_CANCEL",
                "final_customer_message": override_msg,
                "next_route": "decision_agent",
                "transcript": transcript,
                "agent_logs": logs,
            }

        # Priority 4: If customer asked an FAQ / pricing question -> RAG node
        if details.customer_question:
            logs.append(_log("detail_agent", "route_to_rag", f"Detected question: '{details.customer_question}'"))
            return {
                "extracted_json": extracted,
                "language_detected": details.language_detected,
                "llm_mode": exec_mode,
                "next_route": "rag_faq",
                "transcript": transcript,
                "agent_logs": logs,
            }

        # Priority 5: Ambiguous/unclear slot (Case 4: "Come sometime after lunch, maybe")
        if details.is_ambiguous or details.needs_clarification:
            clarify_msg = (
                "Thanks! To avoid technician delay, I need an exact 3-hour slot "
                "(9-12 Morning, 12-3 Afternoon, or 3-6 Evening). "
                "I'm passing this to a human coordinator to confirm your exact time window."
            )
            transcript.append(_turn("agent", clarify_msg, {"stage": "ambiguity_handoff"}))
            logs.append(_log("detail_agent", "ambiguous_slot", details.ambiguity_reason or "Unclear slot preference."))
            return {
                "extracted_json": extracted,
                "language_detected": details.language_detected,
                "llm_mode": exec_mode,
                "routed_to_human": True,
                "handoff_priority": "P2_UNCLEAR",
                "handoff_reason": details.ambiguity_reason or "Ambiguous time slot requires confirmation.",
                "final_status": "HUMAN_HANDOFF_UNCLEAR",
                "final_customer_message": clarify_msg,
                "one_line_reason": f"Ambiguous time preference ({details.preferred_time_slot or 'unclear'}); routed to human to confirm exact slot.",
                "next_route": "human_handoff",
                "transcript": transcript,
                "agent_logs": logs,
            }

        return {
            "extracted_json": extracted,
            "language_detected": details.language_detected,
            "llm_mode": exec_mode,
            "next_route": "decision_agent",
            "transcript": transcript,
            "agent_logs": logs,
        }

    # ── Node 3: RAG FAQ & Price-List Node ─────────────────────────────────
    def rag_faq_node(self, state: VoiceAgentState) -> dict[str, Any]:
        extracted = state.get("extracted_json") or {}
        question = extracted.get("customer_question") or ""
        rag_res = self.faq.answer(question)
        rag_record = rag_res.model_dump()

        transcript = [_turn("agent", rag_res.answer, {"stage": "rag_answer", "answered": rag_res.answered, "citations": rag_res.citations})]
        logs = [
            _log(
                "rag_faq",
                "rag_answered" if rag_res.answered else "rag_abstained_handoff",
                f"score={rag_res.confidence_score:.3f} | citations={rag_res.citations} | escalate={rag_res.escalate_to_human}",
            )
        ]

        if rag_res.escalate_to_human:
            esc_reason = rag_res.escalation_reason or "Question not covered in FAQ/price list."
            is_repair_cost_gap = "repair cost" in esc_reason.lower()
            one_line = (
                "Asked repair cost not covered in KB; agent abstained honestly and escalated to human."
                if is_repair_cost_gap
                else f"Question outside FAQ/price list ({esc_reason.rstrip('.')}); abstained honestly and escalated to human."
            )
            return {
                "rag_interactions": [rag_record],
                "rag_escalate": True,
                "rag_escalation_reason": esc_reason,
                "routed_to_human": True,
                "handoff_priority": "P2_FAQ_GAP",
                "handoff_reason": esc_reason,
                "final_status": "HUMAN_HANDOFF_FAQ",
                "final_customer_message": rag_res.answer,
                "one_line_reason": one_line,
                "next_route": "human_handoff",
                "transcript": transcript,
                "agent_logs": logs,
            }

        # Question answered cleanly! Check if ambiguity still blocks auto-scheduling
        if extracted.get("is_ambiguous"):
            clarify_msg = (
                "To avoid technician delay, I still need an exact 3-hour slot "
                "(9-12 Morning, 12-3 Afternoon, or 3-6 Evening). "
                "I'm passing this to a human coordinator to confirm your exact time window."
            )
            combined_msg = f"{rag_res.answer} | {clarify_msg}"
            transcript.append(_turn("agent", clarify_msg, {"stage": "ambiguity_handoff"}))
            return {
                "rag_interactions": [rag_record],
                "rag_escalate": False,
                "routed_to_human": True,
                "handoff_priority": "P2_UNCLEAR",
                "handoff_reason": extracted.get("ambiguity_reason") or "Time slot still unclear after answering FAQ.",
                "final_status": "HUMAN_HANDOFF_UNCLEAR",
                "final_customer_message": combined_msg,
                "one_line_reason": "FAQ answered from KB, but vague time slot still requires human confirmation.",
                "next_route": "human_handoff",
                "transcript": transcript,
                "agent_logs": logs,
            }

        return {
            "rag_interactions": [rag_record],
            "rag_escalate": False,
            "next_route": "decision_agent",
            "transcript": transcript,
            "agent_logs": logs,
        }

    # ── Node 4: Decision & Scheduling Agent ───────────────────────────────
    def decision_agent_node(self, state: VoiceAgentState) -> dict[str, Any]:
        visit_id = state["visit_id"]
        customer_id = state["customer_id"]
        visit_date = state["visit_date"]
        appliance = state["appliance_type"]
        zone = state["zone"]
        outcome = state.get("call_outcome", "")
        extracted = state.get("extracted_json") or {}
        logs: list[dict[str, Any]] = []
        transcript: list[dict[str, Any]] = []

        # Intentional failure hook for LangSmith failed-trace demonstration
        # Uses the real existing visit_id so FK constraint passes and uq_technician_date_slot fires in BOTH SQLite & PostgreSQL.
        if state.get("force_failure") == "db_double_booking":
            logs.append(_log("decision_agent", "forced_conflict_test", "Attempting duplicate (T1, MORNING_09_12) insert."))
            self.db.assign_schedule_slot(
                visit_date=visit_date,
                technician_id="T1",
                slot_code="MORNING_09_12",
                visit_id=visit_id,
                customer_id=customer_id,
                source="BOOKED_CONFIRMED",
                appliance_type=appliance,
                landmark=state.get("customer_landmark_default"),
                problem_summary="LangSmith failed-trace duplicate booking test",
                decision_reason="Intentional duplicate-slot write to demonstrate DB constraint error trace.",
            )

        # DND opt-out during detail step
        if state.get("dnd_opt_out") or outcome == "DND_OPT_OUT":
            self.db.release_schedule_slot(visit_id)
            self.db.update_visit_status(visit_id, status="DND_OPT_OUT", needs_human_review=False, priority="NORMAL")
            reason = "Customer requested Do-Not-Call; permanently suppressed and slot released."
            logs.append(_log("decision_agent", "dnd_released", reason))
            return {
                "final_status": "DND_OPT_OUT",
                "routed_to_human": False,
                "one_line_reason": reason,
                "next_route": "persist_session",
                "agent_logs": logs,
            }

        # Cancellation (DTMF 2 or Case 3 override after pressing 1)
        if outcome in ("CANCELLED", "OVERRIDE_CANCEL"):
            self.db.release_schedule_slot(visit_id)
            self.db.update_visit_status(visit_id, status="CANCELLED", needs_human_review=False, priority="NORMAL")
            reason = (
                "Pressed 1 then cancelled ('not at home'); visit cancelled and slot freed for waitlist."
                if outcome == "OVERRIDE_CANCEL"
                else "Customer cancelled via DTMF 2; slot freed for waiting list."
            )
            logs.append(_log("decision_agent", "slot_freed", reason))
            return {
                "final_status": "CANCELLED",
                "routed_to_human": False,
                "one_line_reason": reason,
                "next_route": "persist_session",
                "agent_logs": logs,
            }

        # Confirmed or Rescheduled — choose target slot & assign conflict-free technician
        target_slot = extracted.get("slot_code") or state["requested_slot_code"]
        landmark = extracted.get("address_landmark") or state.get("customer_landmark_default")
        problem = extracted.get("appliance_problem") or state.get("reported_issue")
        is_reschedule = outcome == "RESCHEDULE" or (target_slot != state["requested_slot_code"])
        source = "BOOKED_RESCHEDULED" if is_reschedule else "BOOKED_CONFIRMED"

        tech = self.db.find_available_technician(
            visit_date, appliance, target_slot, preferred_zone=zone, exclude_visit_id=visit_id
        )

        if tech is None:
            # Case 5: Requested slot is already full! Release any old booking, offer open alternatives & hand off.
            self.db.release_schedule_slot(visit_id)
            alternatives = self.db.find_alternative_slots(
                visit_date, appliance, exclude_slot=target_slot, preferred_zone=zone, exclude_visit_id=visit_id
            )
            alt_text = (
                ", ".join(f"{a['slot_code']} ({a['display_label']}, {a['technician_name']})" for a in alternatives)
                if alternatives
                else "none available tomorrow"
            )
            msg = (
                f"Sorry, all qualified {appliance} technicians are already fully booked for "
                f"{SLOT_LABELS.get(target_slot, target_slot)}. "
                f"Available alternatives: {alt_text}. I'm passing this to our coordinator to lock your new slot."
            )
            reason = (
                f"Requested {target_slot} is full for {appliance}; offered alternatives ({len(alternatives)} open) "
                "and routed to human without double-booking."
            )
            self.db.update_visit_status(
                visit_id,
                status="RESCHEDULE_NEEDED",
                reported_issue=problem,
                requested_slot_code=target_slot,
                needs_human_review=True,
                priority="P2_HIGH",
            )
            transcript.append(_turn("agent", msg, {"stage": "slot_full_alternatives", "alternatives": alternatives}))
            logs.append(_log("decision_agent", "slot_full_conflict", reason))
            return {
                "final_status": "RESCHEDULE_NEEDED",
                "alternative_slots": alternatives,
                "routed_to_human": True,
                "handoff_priority": "P3_SLOT_CONFLICT",
                "handoff_reason": reason,
                "final_customer_message": msg,
                "one_line_reason": reason,
                "next_route": "human_handoff",
                "transcript": transcript,
                "agent_logs": logs,
            }

        zone_note = (
            f"{tech['primary_zone']} zone match"
            if tech["primary_zone"] == zone
            else f"cross-zone fallback: {tech['primary_zone']} tech for {zone} customer"
        )
        reason = (
            f"Rescheduled to {target_slot} and assigned {tech['technician_id']} ({tech['full_name']}, {zone_note}) matching {appliance} skill."
            if is_reschedule
            else f"Confirmed and assigned {tech['technician_id']} ({tech['full_name']}, {zone_note}) for {target_slot} ({appliance})."
        )

        try:
            self.db.assign_schedule_slot(
                visit_date=visit_date,
                technician_id=tech["technician_id"],
                slot_code=target_slot,
                visit_id=visit_id,
                customer_id=customer_id,
                source=source,
                appliance_type=appliance,
                landmark=landmark,
                problem_summary=problem,
                decision_reason=reason,
                replace_existing=True,
            )
        except SlotConflictError as exc:
            # Concurrency safety net if another worker grabbed that exact slot milliseconds earlier
            alternatives = self.db.find_alternative_slots(
                visit_date, appliance, exclude_slot=target_slot, preferred_zone=zone, exclude_visit_id=visit_id
            )
            alt_text = (
                ", ".join(f"{a['slot_code']} ({a['display_label']}, {a['technician_name']})" for a in alternatives)
                if alternatives
                else "none available tomorrow"
            )
            msg = (
                f"Sorry, slot {SLOT_LABELS.get(target_slot, target_slot)} was just booked by another request. "
                f"Available alternatives: {alt_text}. I'm passing this to our coordinator to lock your slot."
            )
            self.db.update_visit_status(
                visit_id,
                status="RESCHEDULE_NEEDED",
                reported_issue=problem,
                requested_slot_code=target_slot,
                needs_human_review=True,
                priority="P2_HIGH",
            )
            transcript.append(_turn("agent", msg, {"stage": "race_condition_alternatives", "alternatives": alternatives}))
            logs.append(_log("decision_agent", "race_condition_caught", str(exc)))
            return {
                "final_status": "RESCHEDULE_NEEDED",
                "alternative_slots": alternatives,
                "routed_to_human": True,
                "handoff_priority": "P3_SLOT_CONFLICT",
                "handoff_reason": f"Concurrent booking conflict blocked by DB UNIQUE constraint: {exc}",
                "final_customer_message": msg,
                "one_line_reason": f"Blocked race-condition double-booking on {tech['technician_id']} {target_slot}; sent to human.",
                "next_route": "human_handoff",
                "transcript": transcript,
                "agent_logs": logs,
            }

        new_visit_status = "RESCHEDULED" if is_reschedule else "CONFIRMED"
        self.db.update_visit_status(
            visit_id,
            status=new_visit_status,
            reported_issue=problem,
            requested_slot_code=target_slot,
            needs_human_review=False,
            priority="NORMAL",
        )
        loc_phrase = ""
        if landmark:
            lm_clean = landmark.strip()
            has_prep = lm_clean.lower().startswith(
                ("near ", "behind ", "opposite ", "beside ", "in front of ", "at ", "next to ", "outside ")
            )
            loc_phrase = f" {lm_clean[0].lower()}{lm_clean[1:]}" if has_prep else f" near {lm_clean}"
        confirm_msg = (
            f"All set! Technician {tech['full_name']} ({tech['technician_id']}) is scheduled for "
            f"{SLOT_LABELS[target_slot]} tomorrow for your {appliance} ({problem or 'repair check'})"
            f"{loc_phrase}."
        )
        if state.get("rag_interactions"):
            rag_ans = state["rag_interactions"][-1]
            if rag_ans.get("answered"):
                confirm_msg = f"{rag_ans['answer']} | {confirm_msg}"

        transcript.append(_turn("agent", confirm_msg, {"stage": "schedule_confirmed", "technician_id": tech["technician_id"], "slot_code": target_slot}))
        logs.append(_log("decision_agent", "scheduled", reason))

        return {
            "final_status": new_visit_status,
            "assigned_technician_id": tech["technician_id"],
            "assigned_technician_name": tech["full_name"],
            "assigned_slot_code": target_slot,
            "routed_to_human": False,
            "final_customer_message": confirm_msg,
            "one_line_reason": reason,
            "next_route": "persist_session",
            "transcript": transcript,
            "agent_logs": logs,
        }

    # ── Node 5: Human Handoff Node ────────────────────────────────────────
    def human_handoff_node(self, state: VoiceAgentState) -> dict[str, Any]:
        visit_id = state["visit_id"]
        priority = state.get("handoff_priority") or "P2_UNCLEAR"
        reason = state.get("handoff_reason") or state.get("one_line_reason") or "Manual review required."

        status_map = {
            "P0_SAFETY": ("HUMAN_HANDOFF_URGENT", "P0_SAFETY"),
            "P1_URGENT": ("HUMAN_HANDOFF_URGENT", "P1_URGENT"),
            "P2_FAQ_GAP": ("HUMAN_HANDOFF_FAQ", "P2_HIGH"),
            "P2_UNCLEAR": ("HUMAN_HANDOFF_UNCLEAR", "P2_HIGH"),
            "P3_NO_ANSWER": ("NO_ANSWER", "NORMAL"),
            "P3_WRONG_KEY": ("WRONG_KEY", "NORMAL"),
            "P3_SLOT_CONFLICT": ("RESCHEDULE_NEEDED", "P2_HIGH"),
        }
        visit_status, db_priority = status_map.get(priority, ("HUMAN_HANDOFF_UNCLEAR", "P2_HIGH"))
        self.db.release_schedule_slot(visit_id)
        self.db.update_visit_status(
            visit_id,
            status=visit_status,
            needs_human_review=True,
            priority=db_priority,
        )
        logs = [_log("human_handoff", "escalated", f"Priority={priority} | Ticket created | Reason={reason}")]
        return {
            "final_status": state.get("final_status") or visit_status,
            "routed_to_human": True,
            "handoff_priority": priority,
            "handoff_reason": reason,
            "agent_logs": logs,
        }

    # ── Node 6: Persist Full Session Document to MongoDB ──────────────────
    def persist_session_node(self, state: VoiceAgentState) -> dict[str, Any]:
        doc = {
            "session_id": state["session_id"],
            "visit_id": state["visit_id"],
            "customer_id": state["customer_id"],
            "customer_name": state.get("customer_name"),
            "visit_date": state["visit_date"],
            "appliance_type": state["appliance_type"],
            "call_outcome": state.get("call_outcome"),
            "language_detected": state.get("language_detected", "en"),
            "transcript": state.get("transcript", []),
            "extracted_json": state.get("extracted_json"),
            "rag_interactions": state.get("rag_interactions", []),
            "agent_logs": state.get("agent_logs", []),
            "decision_summary": {
                "final_status": state.get("final_status"),
                "assigned_technician_id": state.get("assigned_technician_id"),
                "assigned_slot_code": state.get("assigned_slot_code"),
                "alternative_slots": state.get("alternative_slots", []),
                "one_line_reason": state.get("one_line_reason"),
            },
            "routed_to_human": bool(state.get("routed_to_human", False)),
            "handoff_priority": state.get("handoff_priority"),
            "handoff_reason": state.get("handoff_reason"),
            "dnd_opt_out": bool(state.get("dnd_opt_out", False)),
            "llm_mode": state.get("llm_mode", self.extractor.llm_mode),
            "created_at": _ts(),
        }
        self.mongo.save_call_session(doc)
        return {"agent_logs": [_log("persist_session", "mongo_saved", f"Saved session {doc['session_id']} to {self.mongo.backend_name}.")]}

    # ── Public helper to execute one visit call cleanly ───────────────────
    def run_visit(
        self,
        *,
        visit_id: str,
        dtmf_sequence: list[str],
        customer_reply: str = "",
        session_id: Optional[str] = None,
        force_failure: Optional[str] = None,
    ) -> dict[str, Any]:
        ctx = self.db.get_visit_context(visit_id)
        sid = session_id or f"SES-{visit_id}-{uuid.uuid4().hex[:6]}"
        initial_state: VoiceAgentState = {
            "session_id": sid,
            "visit_id": ctx["visit_id"],
            "customer_id": ctx["customer_id"],
            "customer_name": ctx["customer_name"],
            "phone": ctx["phone"],
            "visit_date": ctx["visit_date"],
            "zone": ctx["zone"],
            "appliance_type": ctx["appliance_type"],
            "reported_issue": ctx.get("reported_issue") or "",
            "requested_slot_code": ctx["requested_slot_code"],
            "original_tech_id": ctx.get("original_tech_id"),
            "customer_landmark_default": ctx.get("customer_landmark"),
            "dtmf_sequence": dtmf_sequence,
            "customer_reply": customer_reply,
            "force_failure": force_failure,
            "rag_interactions": [],
            "transcript": [],
            "agent_logs": [],
            "alternative_slots": [],
            "routed_to_human": False,
            "dnd_opt_out": False,
            "llm_mode": self.extractor.llm_mode,
        }
        config = {
            "run_name": f"voice-agent:{visit_id}",
            "tags": [
                f"visit:{visit_id}",
                f"appliance:{ctx['appliance_type']}",
                f"llm:{self.extractor.llm_mode}",
            ],
            "metadata": {
                "visit_id": visit_id,
                "session_id": sid,
                "visit_date": ctx["visit_date"],
                "force_failure": force_failure or "none",
            },
        }
        return dict(self.graph.invoke(initial_state, config=config))


def create_repair_graph(
    *,
    settings: Settings,
    relational_store: RelationalStore,
    document_store: DocumentStore,
) -> RepairVoiceGraph:
    faq_engine = FAQEngine(settings.kb_path, similarity_threshold=settings.rag_similarity_threshold)
    extractor = DetailExtractor(settings)
    return RepairVoiceGraph(
        settings=settings,
        relational_store=relational_store,
        document_store=document_store,
        faq_engine=faq_engine,
        extractor=extractor,
    )
