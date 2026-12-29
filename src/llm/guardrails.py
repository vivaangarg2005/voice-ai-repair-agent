"""Deterministic safety, DND compliance, override, and multilingual slot guardrails.

These rules act BOTH as:
1. A defense-in-depth safety backstop on top of LLM structured extraction (so a burning
   smell or DND opt-out can NEVER be missed due to LLM hallucination or latency).
2. A clean offline/mock extractor when no external LLM API key is configured.
"""

from __future__ import annotations

import re
from typing import Optional

from src.schemas import ExtractedVisitDetails, SLOT_LABELS

DND_PATTERNS = [
    r"\bdo\s+not\s+call\b",
    r"\bdon'?t\s+call\b",
    r"\bstop\s+calling\b",
    r"\bnever\s+call\b",
    r"\bremove\s+my\s+number\b",
    r"\bunsubscribe\b",
    r"\bdnd\b",
    r"\bcall\s+mat\s+kar",
    r"\bmat\s+call\s+kar",
    r"\bdobara\s+(?:call|phone)\s+mat",
    r"\bmujhe\s+(?:call|phone)\s+mat",
    r"\bcall\s+na\s+kar",
    r"कॉल\s*मत",
    r"दोबारा\s*(?:कॉल|फोन)",
    r"नंबर\s*हटा",
]

SAFETY_URGENT_PATTERNS = [
    (r"\bburn(?:ing|t)?\s+smell\b", "Customer reported a burning smell from the appliance."),
    (r"\bsmell(?:s|ing)?\s+(?:like\s+)?burn", "Customer reported a burning odor from the appliance."),
    (r"\bjali\s+hui\b|\bjalne\s+ki\s+badbu\b", "Customer reported burning smell (Hindi/Hinglish)."),
    (r"\bsmoke\b|\bdhuan\b|धुआं|धुआँ", "Customer reported smoke from the appliance."),
    (r"\bspark(?:s|ing|ed)?\b|\bchingari\b|स्पार्क|चिंगारी", "Customer reported electrical sparking."),
    (r"\bshort\s+circuit\b", "Customer reported a possible short circuit."),
    (r"\belectric(?:al)?\s+shock\b|\bshock\b|\bcurrent\s+lag|\bjhatk[ae]\b|करंट|झटका", "Customer reported electric shock risk."),
    (r"\bgas\s+leak(?:age|ing)?\b|गैस\s*लीक", "Customer reported a gas leak hazard."),
    (r"\bfire\b|\bflame\b|आग\s+लग", "Customer reported fire/flame hazard."),
    (r"जलने\s*की\s*बदबू|जल\s*रहा", "Customer reported burning appliance hazard (Hindi)."),
]

CANCEL_OVERRIDE_PATTERNS = [
    r"\b(?:will|shall)\s+not\s+be\s+(?:at\s+)?home\b",
    r"\bwon'?t\s+be\s+(?:at\s+)?home\b",
    r"\b(?:am|i'?m)\s+not\s+(?:at\s+)?home\b",
    r"\bnobody\s+(?:will\s+be|is)\s+(?:at\s+)?home\b",
    r"\bno\s+one\s+(?:will\s+be|is)\s+(?:at\s+)?home\b",
    r"\bout\s+of\s+town\b",
    r"\bnot\s+available\s+tomorrow\b",
    r"\bnot\s+be\s+available\b",
    r"\bplease\s+cancel\b",
    r"\bcancel\s+(?:it|the\s+visit|my\s+visit|kar)\b",
    # Do not match rescheduling phrases like "don't come late" or "don't come in the morning"
    r"\b(?:do\s+not|don'?t)\s+come(?:\s+(?:tomorrow|today|at\s+all))?\s*(?:[.,!?]|$)",
    r"\bghar\s+(?:par|pe)\s+koi\s+nahi\b",
    r"\bghar\s+(?:par|pe)\s+nahi\b",
    r"\bnahi\s+rahung[ai]\b",
    r"घर\s*पर\s*नहीं|नहीं\s*रहूँ?ग[ाी]|कैंसिल",
]

AMBIGUOUS_TIME_PATTERNS = [
    r"\bsometime\b",
    r"\bmaybe\b",
    r"\bprobably\b",
    r"\bafter\s+lunch\b",
    r"\baround\s+lunch\b",
    r"\bany\s*time\b",
    r"\bwhenever\b",
    r"\bshayad\b",
    r"\bdekhte\s+hain\b",
    r"\bkabhi\s+bhi\b",
    r"\bdopahar\s+ke\s+baad\b",
    r"शायद|कभी\s*भी|दोपहर\s*के\s*बाद",
]

HEDGING_TIME_PATTERNS = [
    r"\bmaybe\b",
    r"\bprobably\b",
    r"\bshayad\b",
    r"\bnot\s+sure\b",
    r"\bdekhte\s+hain\b",
    r"शायद",
]

EXPLICIT_SLOT_RULES: list[tuple[str, str]] = [
    (r"\b(?:9|09)(?::00)?\s*(?:am|a\.m\.)?\s*(?:to|se|-|–)\s*(?:12)(?::00)?\s*(?:pm|p\.m\.|baje)?\b|9(?::00)?\s*से\s*12(?::00)?", "MORNING_09_12"),
    (r"\b(?:12)(?::00)?\s*(?:pm|p\.m\.)?\s*(?:to|se|-|–)\s*(?:3|15)(?::00)?\s*(?:pm|p\.m\.|baje)?\b|12(?::00)?\s*से\s*(?:3|15)(?::00)?", "AFTERNOON_12_15"),
    (r"\b(?:3|15)(?::00)?\s*(?:pm|p\.m\.)?\s*(?:to|se|-|–)\s*(?:6|18)(?::00)?\s*(?:pm|p\.m\.|baje)?\b|3(?::00)?\s*से\s*(?:6|18)(?::00)?", "EVENING_15_18"),
]

SINGLE_TIME_WORD_RULES: list[tuple[str, str]] = [
    (r"\b(?:morning|subah)\b|सुबह", "MORNING_09_12"),
    (r"\b(?:afternoon|dopahar)\b|दोपहर", "AFTERNOON_12_15"),
    (r"\b(?:evening|shaam)\b|शाम", "EVENING_15_18"),
]

NEGATED_TIME_PREFIX_RE = re.compile(
    r"(?:do\s+not|don'?t|not|no|never|skip|avoid)\s+(?:come\s+)?(?:in\s+the\s+|at\s+)?$",
    re.IGNORECASE,
)

APPLIANCE_KEYWORDS: list[tuple[str, str]] = [
    (r"\bwashing\s*machine\b|\bwasher\b|वॉशिंग\s*मशीन", "Washing Machine"),
    (r"\bmicrowave\b|\boven\b|माइक्रोवेव", "Microwave"),
    (r"\bfridge\b|\brefrigerator\b|फ्रिज", "Fridge"),
    (r"\bgeyser\b|\bwater\s*heater\b|गीज़र|गीजर", "Geyser"),
    (r"\bro\b|\bwater\s*purifier\b", "RO"),
    (r"\bair\s*conditioner\b|\bac\b|एसी", "AC"),
]

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
HINGLISH_MARKERS = re.compile(
    r"\b(mera|meri|mere|nahi|kar|raha|rahi|hai|hain|subah|dopahar|shaam|baje|paas|samne|ghar|kal|waise|kya|kitna|aur|se|ke|ko|bhejo|dijiye|badbu|hua|tha|koi|dobara|mat|rahunga|rahungi|baad)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    if not text:
        return "en"
    if DEVANAGARI_RE.search(text):
        return "hi"
    if len(HINGLISH_MARKERS.findall(text)) >= 2:
        return "hinglish"
    return "en"


def check_dnd(text: str) -> bool:
    t = text or ""
    return any(re.search(pat, t, re.IGNORECASE) for pat in DND_PATTERNS)


def check_safety_urgent(text: str) -> Optional[str]:
    t = text or ""
    for pat, reason in SAFETY_URGENT_PATTERNS:
        if re.search(pat, t, re.IGNORECASE):
            return reason
    return None


def check_cancel_override(text: str) -> bool:
    t = text or ""
    return any(re.search(pat, t, re.IGNORECASE) for pat in CANCEL_OVERRIDE_PATTERNS)


def extract_explicit_slot(text: str) -> Optional[str]:
    t = text or ""
    # Hedging words like "maybe" / "shayad" make even a named slot tentative and require confirmation
    if any(re.search(p, t, re.IGNORECASE) for p in HEDGING_TIME_PATTERNS):
        return None
    for pat, code in EXPLICIT_SLOT_RULES:
        for m in re.finditer(pat, t, re.IGNORECASE):
            prefix = t[max(0, m.start() - 28):m.start()]
            if NEGATED_TIME_PREFIX_RE.search(prefix):
                continue
            return code
    # Fall back to single unambiguous time-of-day words ONLY when not ambiguous and not negated
    if not any(re.search(p, t, re.IGNORECASE) for p in AMBIGUOUS_TIME_PATTERNS):
        for pat, code in SINGLE_TIME_WORD_RULES:
            for m in re.finditer(pat, t, re.IGNORECASE):
                prefix = t[max(0, m.start() - 28):m.start()]
                if NEGATED_TIME_PREFIX_RE.search(prefix):
                    continue
                return code
    return None


def extract_question(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t:
        return None
    # Pick the sentence containing '?' if present
    sentences = re.split(r"(?<=[.!?।])\s+", t)
    for sent in sentences:
        if "?" in sent:
            return sent.strip()
    if re.search(r"\b(how much|cost|charge|price|warranty|payment|cancel fee|kitna|kharcha|fees?)\b", t, re.IGNORECASE):
        return t
    return None


def extract_appliance(text: str) -> Optional[str]:
    t = text or ""
    for pat, appliance in APPLIANCE_KEYWORDS:
        if re.search(pat, t, re.IGNORECASE):
            return appliance
    return None


def extract_landmark(text: str) -> Optional[str]:
    t = text or ""
    # 1. Clause-scoped Hindi / Hinglish postpositional landmarks (supports Devanagari + Latin)
    post_pat = r"([A-Za-z0-9\u0900-\u097F][A-Za-z0-9\u0900-\u097F\s\-]{1,45}?(?:ke\s+paas|ke\s+samne|के\s*सामने|के\s*पास))"
    for clause in re.split(r"[,.;!?।]+", t):
        m = re.search(post_pat, clause.strip(), re.IGNORECASE)
        if m:
            candidate = m.group(1).strip(" ,.")
            # Trim common Hinglish problem-description prefixes when there is no comma separator
            candidate = re.sub(
                r"^.*?\b(?:nahi\s+ho\s+raha(?:\s+hai)?|nahi\s+kar\s+raha(?:\s+hai)?|kar\s+raha(?:\s+hai)?|aa\s+rahi(?:\s+hai)?|leak\s+kar\s+raha(?:\s+hai)?|se\s+paani|problem\s+hai|issue\s+hai|landmark\s+is)\s+",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip(" ,.")
            if len(candidate) >= 4:
                return candidate

    # 2. English prepositional landmarks (avoids truncating "Sector 3 Park" or "Gate 12 Market")
    prep_pat = (
        r"(?:near|opposite|behind|beside|landmark(?:\s+is|:)?)\s+"
        r"([A-Za-z0-9\u0900-\u097F][A-Za-z0-9\u0900-\u097F\s\-]{2,45}?)"
        r"(?=[.,!?।]|$|\s+(?:morning|afternoon|evening|subah|dopahar|shaam|please|works|between|from|at\s+\d|\d{1,2}(?::\d{2})?\s*(?:am|pm|to|se|-|–)))"
    )
    m = re.search(prep_pat, t, re.IGNORECASE)
    if m:
        return m.group(1).strip(" ,.")
    return None


def _summarize_problem(text: str, appliance: Optional[str]) -> Optional[str]:
    t = text or ""
    if check_safety_urgent(t):
        hazards: list[str] = []
        if re.search(r"burn(?:ing|t)?\s+smell|smell.*burn|jali\s+hui|jalne\s+ki\s+badbu|जलने\s*की\s*बदबू|जल\s*रहा", t, re.IGNORECASE):
            hazards.append("burning smell")
        if re.search(r"smoke|dhuan|धुआं|धुआँ", t, re.IGNORECASE):
            hazards.append("smoke")
        if re.search(r"spark|chingari|स्पार्क|चिंगारी", t, re.IGNORECASE):
            hazards.append("electrical sparking")
        if re.search(r"short\s+circuit", t, re.IGNORECASE):
            hazards.append("short circuit")
        if re.search(r"shock|current\s+lag|jhatk[ae]|करंट|झटका", t, re.IGNORECASE):
            hazards.append("electric shock")
        if re.search(r"gas\s+leak|गैस\s*लीक", t, re.IGNORECASE):
            hazards.append("gas leak")
        if re.search(r"fire|flame|आग\s+लग", t, re.IGNORECASE):
            hazards.append("fire/flame")
        label = " and ".join(hazards) if hazards else "safety hazard"
        return f"{appliance or 'Appliance'} {label}"
    mappings = [
        (r"not\s+cooling|cooling.*nahi", "Not cooling properly"),
        (r"water\s+dripp|पानी\s*टपक", "Water dripping from unit"),
        (r"drain.*leak|pipe.*leak", "Drainage pipe leaking water"),
        (r"noisy|loud\s+noise|spin", "Noisy spin cycle"),
        (r"not\s+heating|garam\s+nahi", "Not heating properly"),
        (r"leak", "Water leakage reported"),
    ]
    for pat, desc in mappings:
        if re.search(pat, t, re.IGNORECASE):
            return desc
    return None


def deterministic_extract(text: str, default_intent: str = "CONFIRM", fallback_appliance: Optional[str] = None) -> ExtractedVisitDetails:
    """Pure-Python deterministic extractor for offline mode or unit-test consistency."""
    t = (text or "").strip()
    lang = detect_language(t)
    dnd = check_dnd(t)
    urgent_reason = check_safety_urgent(t)
    cancel_override = check_cancel_override(t)
    slot_code = extract_explicit_slot(t)
    is_vague = slot_code is None and any(re.search(p, t, re.IGNORECASE) for p in AMBIGUOUS_TIME_PATTERNS)
    question = extract_question(t)
    appliance = extract_appliance(t) or fallback_appliance
    landmark = extract_landmark(t)
    problem = _summarize_problem(t, appliance)

    if dnd:
        intent = "DND_OPT_OUT"
    elif urgent_reason:
        intent = "URGENT_SAFETY"
    elif cancel_override:
        intent = "CANCEL"
    elif is_vague:
        intent = "RESCHEDULE" if default_intent == "RESCHEDULE" else "UNCLEAR"
    elif question and not problem and not slot_code:
        intent = "ASK_QUESTION"
    else:
        intent = default_intent if default_intent in ("CONFIRM", "CANCEL", "RESCHEDULE") else "CONFIRM"

    preferred_phrase = SLOT_LABELS[slot_code] if slot_code else None
    if is_vague:
        m = re.search(r"(come\s+sometime\s+after\s+lunch(?:,\s*maybe)?|sometime\s+after\s+lunch(?:,\s*maybe)?|after\s+lunch(?:,\s*maybe)?|dopahar\s+ke\s+baad[^.,]*|maybe[^.,]*)", t, re.IGNORECASE)
        preferred_phrase = m.group(0).strip() if m else t

    needs_clarification = bool(is_vague)
    ambiguity_reason = (
        f"Customer gave vague time preference ('{preferred_phrase}') instead of an exact 3-hour slot."
        if is_vague
        else None
    )

    return ExtractedVisitDetails(
        appliance_type=appliance,  # type: ignore[arg-type]
        appliance_problem=problem,
        address_landmark=landmark,
        preferred_time_slot=preferred_phrase,
        slot_code=slot_code,  # type: ignore[arg-type]
        language_detected=lang,  # type: ignore[arg-type]
        customer_intent=intent,  # type: ignore[arg-type]
        is_ambiguous=is_vague,
        ambiguity_reason=ambiguity_reason,
        is_urgent=bool(urgent_reason),
        urgency_reason=urgent_reason,
        dnd_requested=dnd,
        customer_question=question,
        needs_clarification=needs_clarification,
        confidence=0.55 if is_vague else 0.91,
    )


def apply_safety_backstop(details: ExtractedVisitDetails, raw_text: str) -> ExtractedVisitDetails:
    """Enforce non-negotiable DND, safety, override, and ambiguity invariants over LLM output."""
    updates: dict = {}

    if check_dnd(raw_text):
        updates.update(dnd_requested=True, customer_intent="DND_OPT_OUT", needs_clarification=False)

    urgent_reason = check_safety_urgent(raw_text)
    if urgent_reason:
        updates.update(
            is_urgent=True,
            urgency_reason=details.urgency_reason or urgent_reason,
            customer_intent="URGENT_SAFETY",
            needs_clarification=False,
        )

    effective_dnd = bool(details.dnd_requested or updates.get("dnd_requested"))
    effective_urgent = bool(details.is_urgent or updates.get("is_urgent"))

    # Safety always wins over DND/cancel when both appear in the same utterance
    if effective_urgent and not updates.get("is_urgent") and details.customer_intent != "URGENT_SAFETY":
        updates.update(customer_intent="URGENT_SAFETY", needs_clarification=False)

    if not effective_dnd and not effective_urgent and check_cancel_override(raw_text):
        updates.update(customer_intent="CANCEL", is_ambiguous=False, ambiguity_reason=None, needs_clarification=False)

    explicit_slot = extract_explicit_slot(raw_text)
    if explicit_slot and not details.slot_code:
        updates.update(slot_code=explicit_slot, preferred_time_slot=SLOT_LABELS[explicit_slot])

    if not explicit_slot and any(re.search(p, raw_text or "", re.IGNORECASE) for p in AMBIGUOUS_TIME_PATTERNS):
        if not effective_dnd and not effective_urgent and not check_cancel_override(raw_text):
            updates.update(
                slot_code=None,
                is_ambiguous=True,
                needs_clarification=True,
                ambiguity_reason=details.ambiguity_reason
                or "Customer gave a vague time window ('after lunch, maybe' style) instead of an exact slot.",
            )

    if not details.customer_question:
        q = extract_question(raw_text)
        if q:
            updates["customer_question"] = q

    return details.model_copy(update=updates) if updates else details
