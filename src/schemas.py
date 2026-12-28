"""Pydantic schemas for LangChain structured output and API contracts."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

SlotCode = Literal["MORNING_09_12", "AFTERNOON_12_15", "EVENING_15_18"]
ApplianceType = Literal["AC", "Fridge", "Washing Machine", "Microwave", "Geyser", "RO"]
LanguageCode = Literal["en", "hi", "hinglish"]
CustomerIntent = Literal[
    "CONFIRM",
    "CANCEL",
    "RESCHEDULE",
    "URGENT_SAFETY",
    "DND_OPT_OUT",
    "ASK_QUESTION",
    "UNCLEAR",
]

SLOT_LABELS: dict[str, str] = {
    "MORNING_09_12": "09:00 - 12:00",
    "AFTERNOON_12_15": "12:00 - 15:00",
    "EVENING_15_18": "15:00 - 18:00",
}


class ExtractedVisitDetails(BaseModel):
    """Structured JSON extracted from Hindi, Hinglish, or English customer text/speech."""

    appliance_type: Optional[ApplianceType] = Field(
        default=None,
        description="Appliance mentioned: AC, Fridge, Washing Machine, Microwave, Geyser, or RO.",
    )
    appliance_problem: Optional[str] = Field(
        default=None,
        description="Concise English description of the appliance fault or issue.",
    )
    address_landmark: Optional[str] = Field(
        default=None,
        description="Nearby landmark or location clue provided by the customer.",
    )
    preferred_time_slot: Optional[str] = Field(
        default=None,
        description="Customer's stated preferred time phrase or normalized window.",
    )
    slot_code: Optional[SlotCode] = Field(
        default=None,
        description=(
            "Exact slot code ONLY when unambiguous: MORNING_09_12 (9am-12pm), "
            "AFTERNOON_12_15 (12pm-3pm), EVENING_15_18 (3pm-6pm). Leave null if vague or missing."
        ),
    )
    language_detected: LanguageCode = Field(
        default="en",
        description="Detected language of the customer reply: en, hi (Devanagari), or hinglish.",
    )
    customer_intent: CustomerIntent = Field(
        default="CONFIRM",
        description="Primary intent inferred from the customer's follow-up message.",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True if time slot or intent is vague (e.g., 'sometime after lunch, maybe').",
    )
    ambiguity_reason: Optional[str] = Field(
        default=None,
        description="One-line explanation if is_ambiguous is true.",
    )
    is_urgent: bool = Field(
        default=False,
        description="True for safety hazards: burning smell, smoke, sparks, electric shock, gas leak.",
    )
    urgency_reason: Optional[str] = Field(
        default=None,
        description="One-line safety/urgency explanation if is_urgent is true.",
    )
    dnd_requested: bool = Field(
        default=False,
        description="True if customer asks not to be called again / opts out of calls.",
    )
    customer_question: Optional[str] = Field(
        default=None,
        description="Any FAQ/pricing/policy question asked by the customer, verbatim if possible.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True if critical detail is missing, vague, or unanswered question requires human.",
    )
    confidence: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Extraction confidence score between 0 and 1.",
    )


class RAGAnswer(BaseModel):
    """Grounded FAQ/pricing response with explicit abstention flag."""

    question: str
    answered: bool
    answer: str
    confidence_score: float
    citations: list[str] = Field(default_factory=list)
    escalate_to_human: bool = False
    escalation_reason: Optional[str] = None


class DecisionOutput(BaseModel):
    """Scheduling / routing decision with mandatory one-line reason."""

    final_status: str
    assigned_technician_id: Optional[str] = None
    assigned_slot_code: Optional[SlotCode] = None
    alternative_slots: list[dict[str, str]] = Field(default_factory=list)
    routed_to_human: bool = False
    handoff_priority: Optional[str] = None
    handoff_reason: Optional[str] = None
    one_line_reason: str
