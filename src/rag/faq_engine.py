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

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schemas import RAGAnswer

# Queries asking for custom/variable repair quotes that are NOT in our fixed routine price list
UNKNOWN_REPAIR_COST_PATTERNS = [
    r"\brepair\s+cost\b",
    r"\bcost\s+(?:of|to)\s+repair\b",
    r"\bhow\s+much\s+(?:will|would|does)\s+(?:the\s+)?repair\b",
    r"\bexact\s+(?:repair|quote|price|cost|bill|estimate)\b",
    r"\btotal\s+(?:repair|bill|cost)\b",
    r"\b(?:pcb|compressor|motor|gas\s+refill|magnetron|heating\s+element|coil)\s+(?:cost|price|charge|rate)\b",
    r"\bkitna\s+(?:kharcha|paisa|bill|cost).*(?:repair|theek|banane)\b",
    r"मरम्मत\s+का\s+खर्च|रिपेयर\s+का\s+खर्च|कितना\s+खर्च",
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
        corpus = [f"{c.section_title}\n{c.content}" for c in self.chunks]
        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._word_mat = self._word_vec.fit_transform(corpus)
        self._char_mat = self._char_vec.fit_transform(corpus)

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

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[KBChunk, float]]:
        q_w = self._word_vec.transform([query])
        q_c = self._char_vec.transform([query])
        sim_w = cosine_similarity(q_w, self._word_mat).ravel()
        sim_c = cosine_similarity(q_c, self._char_mat).ravel()
        hybrid = 0.65 * sim_w + 0.35 * sim_c
        top_idx = np.argsort(hybrid)[::-1][:top_k]
        return [(self.chunks[int(i)], float(hybrid[int(i)])) for i in top_idx]

    @staticmethod
    def _extract_best_snippet(question: str, chunk: KBChunk) -> str:
        ql = question.lower()
        lines = [ln.strip() for ln in chunk.content.splitlines() if ln.strip()]
        if "ac" in ql and ("clean" in ql or "service" in ql or "charge" in ql):
            for ln in lines:
                if "ac general cleaning" in ln.lower():
                    return f"From our fixed price list: {ln.lstrip('- ')}"
        if "washing machine" in ql and "clean" in ql:
            for ln in lines:
                if "drum cleaning" in ln.lower():
                    return f"From our fixed price list: {ln.lstrip('- ')}"
        if any(k in ql for k in ("inspection", "visiting", "diagnostic")):
            for ln in lines:
                if "inspection" in ln.lower():
                    return f"From our fixed price list: {ln.lstrip('- ')}"
        if "warranty" in ql:
            return " ".join(lines[:2])
        if any(k in ql for k in ("payment", "upi", "cash", "card")):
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
        asks_listed_routine = any(re.search(p, q, re.IGNORECASE) for p in LISTED_ROUTINE_SERVICE_PATTERNS)

        # Case 7 guard: Refuse to guess variable repair costs not present in our fixed price list!
        if asks_unknown_repair and not asks_listed_routine:
            return RAGAnswer(
                question=q,
                answered=False,
                answer=(
                    "I don't know the exact repair cost because variable repair and spare-part estimates "
                    "aren't in my fixed price list (final cost requires an on-site diagnosis). "
                    "I'm passing your request to a human support specialist who will confirm the quote with you."
                ),
                confidence_score=round(best_score, 3),
                citations=[],
                escalate_to_human=True,
                escalation_reason="FAQ gap: customer asked for exact repair cost not listed in knowledge base.",
            )

        # General abstention when similarity is too weak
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

        snippet = self._extract_best_snippet(q, best_chunk)
        return RAGAnswer(
            question=q,
            answered=True,
            answer=snippet,
            confidence_score=round(best_score, 3),
            citations=[f"{best_chunk.chunk_id}: {best_chunk.section_title}"],
            escalate_to_human=False,
        )
