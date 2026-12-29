"""LangChain structured extraction chain (Gemini / OpenAI / offline deterministic)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate

from src.config import Settings
from src.llm.guardrails import apply_safety_backstop, deterministic_extract
from src.schemas import ExtractedVisitDetails

logger = logging.getLogger(__name__)

_CIRCUIT_BREAKER_THRESHOLD = 2
_CIRCUIT_BREAKER_COOLDOWN_S = 30.0

EXTRACTION_SYSTEM_PROMPT = """You are the Detail Collection Agent for HomeCare Appliances (India).
Convert the customer's Hindi (Devanagari), Hinglish, or English reply into strictly valid JSON matching the ExtractedVisitDetails schema.

Available standard 3-hour time slots:
- MORNING_09_12: 09:00 - 12:00 (subah 9 se 12)
- AFTERNOON_12_15: 12:00 - 15:00 (dopahar 12 se 3)
- EVENING_15_18: 15:00 - 18:00 (shaam 3 se 6)

Critical Rules:
1. Never invent or guess a slot_code for vague phrases like "sometime after lunch, maybe" or "anytime". Set slot_code=null, is_ambiguous=true, needs_clarification=true.
2. Flag burning smell, smoke, sparks, electric shock, short circuit, gas leak, or fire as is_urgent=true and customer_intent="URGENT_SAFETY".
3. Flag "Do not call me again" / "call mat karo" / opt-out requests as dnd_requested=true and customer_intent="DND_OPT_OUT".
4. If the customer originally pressed 1 to confirm but now says they will NOT be home or want to cancel, set customer_intent="CANCEL".
5. If the customer asks a question (price, cost, warranty, hours, cancellation), preserve it in customer_question.
6. Write appliance_problem concisely in English even when the input is Hindi/Hinglish.
"""

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", EXTRACTION_SYSTEM_PROMPT),
        (
            "human",
            "Booked appliance: {appliance_type}\n"
            "Initial DTMF intent: {dtmf_intent}\n"
            "Customer reply: {customer_reply}",
        ),
    ]
)


def build_chat_model(settings: Settings) -> tuple[Optional[Any], str]:
    """Instantiate a LangChain ChatModel based on available credentials."""
    mode = settings.resolve_llm_mode()
    if mode == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.gemini_api_key,
                max_retries=1,
                timeout=20,
            )
            return llm, f"gemini:{settings.gemini_model}"
        except Exception as exc:  # pragma: no cover
            logger.warning("Gemini init failed (%s); falling back to mock_offline.", exc)
            return None, "mock_offline"

    if mode == "openai":
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=settings.openai_model,
                api_key=settings.openai_api_key,
                temperature=0.0,
                max_retries=1,
                timeout=20,
            )
            return llm, f"openai:{settings.openai_model}"
        except Exception as exc:  # pragma: no cover
            logger.warning("OpenAI init failed (%s); falling back to mock_offline.", exc)
            return None, "mock_offline"

    return None, "mock_offline"


class DetailExtractor:
    """Runs LangChain prompt -> LLM -> structured Pydantic output with safety backstop."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm, self.llm_mode = build_chat_model(settings)
        self._structured_chain = None
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        if self.llm is not None:
            self._structured_chain = EXTRACTION_PROMPT | self.llm.with_structured_output(ExtractedVisitDetails)

    def extract(
        self,
        *,
        customer_reply: str,
        appliance_type: Optional[str],
        dtmf_intent: str,
        force_parse_error: bool = False,
    ) -> tuple[ExtractedVisitDetails, str]:
        """Extract structured JSON. Returns (details, execution_mode)."""
        if force_parse_error:
            # Used specifically by the LangSmith failed-trace demonstration
            from langchain_core.exceptions import OutputParserException

            raise OutputParserException(
                "Simulated malformed LLM JSON output: missing required enum field 'customer_intent' "
                "and invalid slot_code='AFTER_LUNCH_MAYBE'.",
                llm_output='{"appliance_problem": "AC issue", "slot_code": "AFTER_LUNCH_MAYBE"}',
            )

        if self._structured_chain is not None:
            with self._lock:
                circuit_open = time.monotonic() < self._circuit_open_until
            if circuit_open:
                fallback = deterministic_extract(
                    customer_reply, default_intent=dtmf_intent, fallback_appliance=appliance_type
                )
                return fallback, f"{self.llm_mode}->circuit_open_guardrail"
            try:
                result = self._structured_chain.invoke(
                    {
                        "appliance_type": appliance_type or "Unknown",
                        "dtmf_intent": dtmf_intent,
                        "customer_reply": customer_reply,
                    }
                )
                if isinstance(result, dict):
                    result = ExtractedVisitDetails.model_validate(result)
                if isinstance(result, ExtractedVisitDetails):
                    with self._lock:
                        self._consecutive_failures = 0
                        self._circuit_open_until = 0.0
                    safe = apply_safety_backstop(result, customer_reply)
                    return safe, self.llm_mode
                logger.warning("Unexpected structured output type (%s); using deterministic backstop.", type(result).__name__)
                fallback = deterministic_extract(
                    customer_reply, default_intent=dtmf_intent, fallback_appliance=appliance_type
                )
                return fallback, f"{self.llm_mode}->fallback_guardrail"
            except Exception as exc:
                with self._lock:
                    self._consecutive_failures += 1
                    failures = self._consecutive_failures
                    if failures >= _CIRCUIT_BREAKER_THRESHOLD:
                        self._circuit_open_until = time.monotonic() + _CIRCUIT_BREAKER_COOLDOWN_S
                if failures >= _CIRCUIT_BREAKER_THRESHOLD:
                    logger.warning(
                        "Live LLM failed %dx (%s); opening circuit breaker for %.0fs.",
                        failures,
                        exc,
                        _CIRCUIT_BREAKER_COOLDOWN_S,
                    )
                else:
                    logger.warning("Live LLM call failed (%s); using deterministic backstop.", exc)
                fallback = deterministic_extract(
                    customer_reply, default_intent=dtmf_intent, fallback_appliance=appliance_type
                )
                return fallback, f"{self.llm_mode}->fallback_guardrail"

        result = deterministic_extract(
            customer_reply, default_intent=dtmf_intent, fallback_appliance=appliance_type
        )
        return result, "mock_offline"
