"""Hybrid RAG FAQ & Fixed Price-List engine with strict out-of-scope abstention.

Uses pure-Python scikit-learn hybrid TF-IDF (word n-grams + char_wb n-grams for Hinglish
fuzzy matching) with cosine similarity over Markdown section chunks. If the question asks
for an unknown variable repair cost (e.g., 'How much will the repair cost?') or scores
below threshold, it explicitly abstains and routes the case to a human agent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schemas import RAGAnswer

_FAQ_STOP_WORDS = list(ENGLISH_STOP_WORDS | {"offer", "offers", "provide", "provides", "need", "want", "tell", "know"})

# Queries asking for custom/variable repair quotes that are NOT in our fixed routine price list
UNKNOWN_REPAIR_COST_PATTERNS = [
    r"\brepair\s+(?:cost|price|charge|fee|bill|estimate|quote)\b",
    r"\bcost\s+(?:of|to)\s+(?:repair|fix|replace)\b",
    r"\breplacement\s+(?:cost|price|charge|fee|rate|estimate|quote)\b",
    r"\bgas\s+refill(?:ing)?\b",
    r"\bhow\s+much\s+(?:will|would|does|is)\s+(?:it\s+cost\s+to\s+|the\s+|a\s+(?:new\s+)?)?(?:repair|fix|replace|compressor|pcb|motor|magnetron|coil|heating\s+element)\b",
    r"\bhow\s+much\s+(?:to|for)\s+(?:fix|repair|replace)\b",
    r"\bfix(?:ing)?\b.{0,25}\b(?:cost|price|charge|bill|estimate|quote)\b",
    r"\bexact\s+(?:repair|quote|price|cost|bill|estimate)\b",
    r"\btotal\s+(?:repair|bill|cost)\b",
    r"\b(?:pcb|compressor|motor|gas\s+refill(?:ing)?|magnetron|heating\s+element|coil|fan)\b.{0,25}\b(?:cost|price|charge|rate|replacement|kharcha|kitna)\b",
    r"\b(?:kitna|kharcha).{0,30}\b(?:repair|theek|banane|marammat|gas\s+refill|kharcha|kitna)\b",
    r"\bmarammat\b",
    r"मरम्मत\s+का\s+खर्च|रिपेयर\s+का\s+खर्च|कितना\s+खर्च",
]

# Light query-time synonym & Hindi Devanagari expansion for valid in-KB FAQ terms
_QUERY_SYNONYMS: list[tuple[str, str]] = [
    (r"\bvisiting\s+(?:fee|charge)\b", "visiting doorstep inspection diagnostic visit fee"),
    (r"\baccept\s+cash\b", "accept cash payment methods"),
    (r"\bhow\s+(?:can|do)\s+i\s+pay\b", "payment methods upi card cash"),
    (r"\btimings?\b", "service hours time slots 9am 6pm"),
    (r"\b(?:sundays?|weekends?)\b", "monday to sunday service hours open"),
    (r"\bdnd\b", "do not call dnd privacy policy"),
    (r"\bgeyser\s+servic(?:e|ing)\b", "geyser routine descaling check"),
    (r"\bfridge\s+tune[\s\-]?up\b", "refrigerator routine gasket check cooling tune-up"),
    (r"एसी", "ac"),
    (r"वाशिंग\s*मशीन", "washing machine"),
    (r"फ्रिज", "fridge refrigerator"),
    (r"माइक्रोवेव", "microwave"),
    (r"गीज़र|गीजर", "geyser"),
    (r"सर्विस", "general cleaning service"),
    (r"क्लीनिंग", "cleaning"),
    (r"चार्ज|प्राइस", "price charge"),
    (r"कैंसिल", "cancel cancellation fee"),
    (r"वारंटी", "warranty"),
    (r"पेमेंट", "payment upi cash"),
    (r"समय|टाइमिंग", "service hours timings"),
    (r"मरम्मत|रिपेयर", "repair cost"),
]

# Routine fixed-service queries that ARE explicitly answered in our KB
LISTED_ROUTINE_SERVICE_PATTERNS = [
    r"\bgeneral\s+(?:cleaning|service)\b",
    r"\bfoam\s+jet\b",
    r"\bdrum\s+cleaning\b",
    r"\bdescaling\b",
    r"\bvisiting\s+(?:fee|charge)\b",
    r"\binspection\s+(?:fee|charge)\b",
    r"\bdiagnostic\s+(?:fee|charge)\b",
    r"\bgasket\s+check\b",
    r"\bcheck[\s\-]?up\b",
    r"\bcleaning\s+service\b",
]


@dataclass
class KBChunk:
    section_title: str
    content: str
    chunk_id: str


class FAQEngine:
    """Grounded FAQ/pricing retriever that refuses to guess ungrounded repair quotes."""

    def __init__(self, kb_path: Path, similarity_threshold: float = 0.22) -> None:
        self.kb_path = kb_path
        self.similarity_threshold = similarity_threshold
        self.chunks = self._load_and_chunk(kb_path)
        self._entry_texts: list[str] = []
        self._entry_chunk_idx: list[int] = []
        for idx, c in enumerate(self.chunks):
            self._entry_texts.append(f"{c.section_title}\n{c.content}")
            self._entry_chunk_idx.append(idx)
            # Also index individual FAQ/price lines so multi-item or bilingual sections match cleanly
            for raw_ln in c.content.splitlines():
                ln = raw_ln.strip()
                if len(ln) >= 15 and not ln.lower().startswith("note:"):
                    cleaned = ln.lstrip("- ").strip()
                    self._entry_texts.append(f"{c.section_title}\n{cleaned}")
                    self._entry_chunk_idx.append(idx)
        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=_FAQ_STOP_WORDS, sublinear_tf=True)
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._word_mat = self._word_vec.fit_transform(self._entry_texts)
        self._char_mat = self._char_vec.fit_transform(self._entry_texts)

    @staticmethod
    def _load_and_chunk(kb_path: Path) -> list[KBChunk]:
        raw = kb_path.read_text(encoding="utf-8")
        sections = re.split(r"^##\s+Section:\s*", raw, flags=re.MULTILINE)
        chunks: list[KBChunk] = []
        idx = 1
        for sec in sections[1:]:
            lines = sec.strip().splitlines()
            if not lines:
                continue
            title = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            chunks.append(KBChunk(section_title=title, content=body, chunk_id=f"KB-{idx:02d}"))
            idx += 1
        return chunks

    @staticmethod
    def _expand_query(query: str) -> str:
        expanded = query
        for pat, extra in _QUERY_SYNONYMS:
            if re.search(pat, expanded, re.IGNORECASE):
                expanded = f"{expanded} {extra}"
        return expanded

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[KBChunk, float]]:
        expanded = self._expand_query(query)
        q_w = self._word_vec.transform([expanded])
        q_c = self._char_vec.transform([expanded])
        sim_w = cosine_similarity(q_w, self._word_mat).ravel()
        sim_c = cosine_similarity(q_c, self._char_mat).ravel()
        hybrid = 0.65 * sim_w + 0.35 * sim_c

        # Aggregate max score per KB section chunk
        best_by_chunk: dict[int, float] = {}
        for entry_idx, score in enumerate(hybrid):
            c_idx = self._entry_chunk_idx[entry_idx]
            fscore = float(score)
            if fscore > best_by_chunk.get(c_idx, -1.0):
                best_by_chunk[c_idx] = fscore
        ranked = sorted(best_by_chunk.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.chunks[c_idx], score) for c_idx, score in ranked]

    @staticmethod
    def _find_line(lines: list[str], needle: str) -> str | None:
        for ln in lines:
            if needle in ln.lower():
                return f"From our fixed price list: {ln.lstrip('- ')}"
        return None

    @classmethod
    def _extract_best_snippet(cls, question: str, chunk: KBChunk) -> str:
        ql = question.lower()
        lines = [ln.strip() for ln in chunk.content.splitlines() if ln.strip()]
        if "fixed routine service" in chunk.section_title.lower():
            if re.search(r"\bwashing\s+machine\b|\bdrum\s+clean", ql):
                hit = cls._find_line(lines, "washing machine drum cleaning")
                if hit:
                    return hit
            if re.search(r"\b(?:fridge|refrigerator|gasket)\b", ql):
                hit = cls._find_line(lines, "refrigerator routine gasket")
                if hit:
                    return hit
            if re.search(r"\bmicrowave\b", ql):
                hit = cls._find_line(lines, "microwave routine check-up")
                if hit:
                    return hit
            if re.search(r"\bgeyser\b|\bdescal", ql):
                hit = cls._find_line(lines, "geyser routine descaling")
                if hit:
                    return hit
            if re.search(r"\bro\b|\bfilter\b|\bmembrane\b|\bwater\s+purifier\b", ql):
                hit = cls._find_line(lines, "ro filter membrane check-up")
                if hit:
                    return hit
            if re.search(r"\b(?:inspection|visiting|diagnostic)\b", ql):
                hit = cls._find_line(lines, "standard doorstep inspection")
                if hit:
                    return hit
            if re.search(r"\bac\b|\bair\s+conditioner\b|\bfoam\s+jet\b", ql):
                hit = cls._find_line(lines, "ac general cleaning")
                if hit:
                    return hit
        if "warranty" in ql:
            return " ".join(lines[:2])
        if any(k in ql for k in ("payment", "upi", "cash", "card", "paytm", "gpay", "phonepe")):
            return " ".join(lines[:2])
        if any(k in ql for k in ("cancel", "reschedule")):
            return " ".join(lines[:2])
        if any(k in ql for k in ("hour", "timing", "slot", "open")):
            return " ".join(lines[:4])
        return " ".join(lines[:2])

    def answer(self, question: str) -> RAGAnswer:
        q = (question or "").strip()
        if not q:
            return RAGAnswer(
                question=q,
                answered=False,
                answer="No customer question provided.",
                confidence_score=0.0,
                escalate_to_human=False,
            )

        hits = self.retrieve(q, top_k=2)
        best_chunk, best_score = hits[0]

        asks_unknown_repair = any(re.search(p, q, re.IGNORECASE) for p in UNKNOWN_REPAIR_COST_PATTERNS)
        asks_inspection = bool(re.search(r"\b(?:inspection|visiting|diagnostic)\s*(?:fee|charge)?\b", q, re.IGNORECASE))
        asks_ro_checkup_note = bool(re.search(r"\bro\b.*\breplacement\b|\bfilter\s+replacement\b", q, re.IGNORECASE))

        # Case 7 guard: NEVER bypass unknown repair/replacement-cost abstention even if routine fees are mentioned
        if asks_unknown_repair:
            if asks_inspection:
                ans = (
                    "I don't know the exact repair cost because variable repair and spare-part estimates "
                    "aren't in my fixed price list (final cost requires an on-site diagnosis). "
                    "I can confirm our standard doorstep inspection fee is ₹199 (waived if you approve the quote). "
                    "I'm passing your request to a human support specialist who will confirm the repair quote with you."
                )
                citations = ["KB-02: Fixed Routine Service & Cleaning Prices (NOT Repair Estimates)"]
            elif asks_ro_checkup_note:
                ans = (
                    "I don't know the exact RO filter replacement cost because replacement parts are billed separately "
                    "after on-site inspection and aren't in my fixed price list. "
                    "I can confirm the routine RO membrane check-up fee is ₹199 (excluding parts). "
                    "I'm passing your request to a human support specialist who will confirm the replacement quote."
                )
                citations = ["KB-02: Fixed Routine Service & Cleaning Prices (NOT Repair Estimates)"]
            else:
                ans = (
                    "I don't know the exact repair cost because variable repair and spare-part estimates "
                    "aren't in my fixed price list (final cost requires an on-site diagnosis). "
                    "I'm passing your request to a human support specialist who will confirm the quote with you."
                )
                citations = []
            return RAGAnswer(
                question=q,
                answered=False,
                answer=ans,
                confidence_score=round(best_score, 3),
                citations=citations,
                escalate_to_human=True,
                escalation_reason="FAQ gap: customer asked for exact repair cost not listed in knowledge base.",
            )

        # General abstention when similarity is too weak or the query is just a bare generic word like "the service"
        meaningful_tokens = [tok for tok in re.findall(r"[a-z0-9\u0900-\u097F]+", q.lower()) if tok not in ENGLISH_STOP_WORDS]
        if meaningful_tokens == ["service"]:
            return RAGAnswer(
                question=q,
                answered=False,
                answer=(
                    "Could you clarify what you'd like to know about our service (for example: hours, "
                    "cleaning prices, warranty, cancellation, or payment methods)? I'm connecting a human agent just in case."
                ),
                confidence_score=round(best_score, 3),
                citations=[],
                escalate_to_human=True,
                escalation_reason="Query too vague ('service' only); routed to human for clarification.",
            )

        if best_score < self.similarity_threshold:
            return RAGAnswer(
                question=q,
                answered=False,
                answer=(
                    "I don't have a verified answer to that question in my FAQ or fixed price list, "
                    "so I don't want to guess. I'm handing your call over to a human agent who can help accurately."
                ),
                confidence_score=round(best_score, 3),
                citations=[],
                escalate_to_human=True,
                escalation_reason=f"RAG low confidence ({best_score:.2f} < {self.similarity_threshold:.2f}); routed to human.",
            )

        snippet = self._extract_best_snippet(self._expand_query(q), best_chunk)
        return RAGAnswer(
            question=q,
            answered=True,
            answer=snippet,
            confidence_score=round(best_score, 3),
            citations=[f"{best_chunk.chunk_id}: {best_chunk.section_title}"],
            escalate_to_human=False,
        )
