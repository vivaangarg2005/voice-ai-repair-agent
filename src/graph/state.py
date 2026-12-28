"""Typed LangGraph state with append-only reducers for transcripts and audit logs."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional
from typing_extensions import TypedDict


class VoiceAgentState(TypedDict, total=False):
    # Identifiers & seed context
    session_id: str
    visit_id: str
    customer_id: str
    customer_name: str
    phone: str
    visit_date: str
    zone: str
    appliance_type: str
    reported_issue: str
    requested_slot_code: str
    original_tech_id: Optional[str]
    customer_landmark_default: Optional[str]

    # Simulated / live call inputs
    dtmf_sequence: list[str]
    customer_reply: str
    force_failure: Optional[str]  # None | "db_double_booking" | "llm_parse_error"

    # Calling agent outputs
    call_outcome: str  # SKIPPED_DND | CONFIRMED | CANCELLED | RESCHEDULE | WRONG_KEY | NO_ANSWER | DND_OPT_OUT
    dtmf_intent: str
    attempts_used: int
    next_route: str

    # Detail agent & RAG outputs
    extracted_json: Optional[dict[str, Any]]
    language_detected: str
    rag_interactions: Annotated[list[dict[str, Any]], operator.add]
    rag_escalate: bool
    rag_escalation_reason: Optional[str]

    # Decision agent & human handoff outputs
    final_status: str
    assigned_technician_id: Optional[str]
    assigned_technician_name: Optional[str]
    assigned_slot_code: Optional[str]
    alternative_slots: list[dict[str, str]]
    routed_to_human: bool
    handoff_priority: Optional[str]
    handoff_reason: Optional[str]
    dnd_opt_out: bool
    one_line_reason: str
    final_customer_message: str
    llm_mode: str

    # Append-only audit trails saved into MongoDB
    transcript: Annotated[list[dict[str, Any]], operator.add]
    agent_logs: Annotated[list[dict[str, Any]], operator.add]
