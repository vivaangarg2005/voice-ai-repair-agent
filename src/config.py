"""Central configuration loaded from environment variables / `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def is_configured_secret(value: str) -> bool:
    """Return True only when an env var holds a real key (not empty or `.env.example` placeholder)."""
    cleaned = (value or "").strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered.startswith("your_") or lowered.endswith("_here") or "placeholder" in lowered:
        return False
    return True


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    langsmith_tracing: bool = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "voice-ai-repair-agent")

    postgres_url: str = os.getenv("POSTGRES_URL", "")
    mongo_uri: str = os.getenv("MONGO_URI", "")
    mongo_db_name: str = os.getenv("MONGO_DB_NAME", "repair_agent")

    visit_date: str = os.getenv("VISIT_DATE", "2026-12-29")
    rag_similarity_threshold: float = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.22"))
    max_wrong_key_retries: int = int(os.getenv("MAX_WRONG_KEY_RETRIES", "2"))
    max_no_answer_retries: int = int(os.getenv("MAX_NO_ANSWER_RETRIES", "2"))

    mock_data_path: Path = PROJECT_ROOT / "data" / "mock_data.json"
    kb_path: Path = PROJECT_ROOT / "data" / "knowledge_base" / "faq_and_pricing.md"
    finetuning_path: Path = PROJECT_ROOT / "data" / "finetuning_samples.jsonl"
    sqlite_path: Path = PROJECT_ROOT / "outputs" / "local_postgres.db"
    local_mongo_path: Path = PROJECT_ROOT / "outputs" / "local_mongo_call_sessions.jsonl"
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    def resolve_llm_mode(self) -> str:
        """Choose the active LLM mode cleanly without hiding fallbacks."""
        has_gemini = is_configured_secret(self.gemini_api_key)
        has_openai = is_configured_secret(self.openai_api_key)
        if self.llm_provider == "mock":
            return "mock_offline"
        if self.llm_provider == "gemini" and has_gemini:
            return "gemini"
        if self.llm_provider == "openai" and has_openai:
            return "openai"
        if self.llm_provider == "auto":
            if has_gemini:
                return "gemini"
            if has_openai:
                return "openai"
        return "mock_offline"


def get_settings() -> Settings:
    return Settings()
