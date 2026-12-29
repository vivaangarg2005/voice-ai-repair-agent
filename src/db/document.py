"""Document store for call transcripts, extracted JSON, RAG logs & agent decisions.

Uses live MongoDB (`pymongo`) when MONGO_URI is set, otherwise persists Mongo-compatible
JSON documents locally in JSONL format with dot-notation filter query support.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional, Protocol

from src.config import Settings


def _get_nested(doc: dict[str, Any], dotted_key: str) -> Any:
    current: Any = doc
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


class DocumentStore(Protocol):
    backend_name: str

    def reset(self) -> None: ...
    def save_call_session(self, doc: dict[str, Any]) -> str: ...
    def find(self, query: dict[str, Any]) -> list[dict[str, Any]]: ...
    def find_human_handoffs(self, visit_date: Optional[str] = None) -> list[dict[str, Any]]: ...
    def find_session_by_visit(self, visit_id: str) -> Optional[dict[str, Any]]: ...
    def all_sessions(self) -> list[dict[str, Any]]: ...
    def get_human_handoff_mongo_query(self) -> str: ...
    def close(self) -> None: ...


class LocalMongoDocumentStore:
    """File-backed Mongo-compatible JSONL document store for zero-setup demos."""

    backend_name = "local_jsonl_mirror_of_mongodb"

    def __init__(self, jsonl_path: Path) -> None:
        self.jsonl_path = jsonl_path
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._docs: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        with self._lock:
            self._docs = []
            if self.jsonl_path.exists():
                for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        self._docs.append(json.loads(line))

    def _flush(self) -> None:
        text = "\n".join(json.dumps(d, ensure_ascii=False) for d in self._docs)
        content = (text + "\n") if text else ""
        fd, tmp_name = tempfile.mkstemp(dir=str(self.jsonl_path.parent), prefix=".mongo_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.replace(tmp_name, self.jsonl_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def close(self) -> None:
        pass

    def reset(self) -> None:
        with self._lock:
            self._docs = []
            self._flush()

    def save_call_session(self, doc: dict[str, Any]) -> str:
        session_id = doc["session_id"]
        clean = json.loads(json.dumps(doc, ensure_ascii=False, default=str))
        with self._lock:
            self._docs = [d for d in self._docs if d.get("session_id") != session_id]
            self._docs.append(clean)
            self._flush()
        return session_id

    def find(self, query: dict[str, Any]) -> list[dict[str, Any]]:
        with self._lock:
            results = []
            for doc in self._docs:
                if all(_get_nested(doc, k) == v for k, v in query.items()):
                    results.append(copy.deepcopy(doc))
            return results

    def find_human_handoffs(self, visit_date: Optional[str] = None) -> list[dict[str, Any]]:
        q: dict[str, Any] = {"routed_to_human": True}
        if visit_date:
            q["visit_date"] = visit_date
        docs = self.find(q)
        # Matches db/mongodb/queries.js: .sort({ handoff_priority: 1, created_at: -1 })
        docs.sort(key=lambda d: d.get("created_at") or "", reverse=True)
        docs.sort(key=lambda d: d.get("handoff_priority") or "P9")
        return docs

    def find_session_by_visit(self, visit_id: str) -> Optional[dict[str, Any]]:
        matches = self.find({"visit_id": visit_id})
        if not matches:
            return None
        # Match MongoDocumentStore: newest created_at first
        matches.sort(key=lambda d: d.get("created_at") or "", reverse=True)
        return matches[0]

    def all_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._docs)

    def get_human_handoff_mongo_query(self) -> str:
        return """db.call_sessions.find(
  { routed_to_human: true },
  { _id: 0, session_id: 1, visit_id: 1, handoff_priority: 1, handoff_reason: 1, "decision_summary.one_line_reason": 1 }
).sort({ handoff_priority: 1, created_at: -1 });"""


class MongoDocumentStore:
    """Real MongoDB store using pymongo (activated when MONGO_URI is set)."""

    backend_name = "mongodb_live"

    def __init__(self, mongo_uri: str, db_name: str) -> None:
        from pymongo import ASCENDING, DESCENDING, MongoClient

        self.client = MongoClient(mongo_uri, serverSelectionTimeoutMS=4000)
        self.db = self.client[db_name]
        self.col = self.db["call_sessions"]
        self.col.create_index([("session_id", ASCENDING)], unique=True)
        self.col.create_index([("routed_to_human", ASCENDING), ("handoff_priority", ASCENDING), ("created_at", DESCENDING)])
        self.col.create_index([("visit_id", ASCENDING), ("visit_date", ASCENDING)])
        self.col.create_index([("extracted_json.is_urgent", ASCENDING)])

    def close(self) -> None:
        self.client.close()

    def reset(self) -> None:
        self.col.delete_many({})

    def save_call_session(self, doc: dict[str, Any]) -> str:
        clean = json.loads(json.dumps(doc, ensure_ascii=False, default=str))
        self.col.replace_one({"session_id": clean["session_id"]}, clean, upsert=True)
        return clean["session_id"]

    def find(self, query: dict[str, Any]) -> list[dict[str, Any]]:
        return list(self.col.find(query, {"_id": 0}))

    def find_human_handoffs(self, visit_date: Optional[str] = None) -> list[dict[str, Any]]:
        q: dict[str, Any] = {"routed_to_human": True}
        if visit_date:
            q["visit_date"] = visit_date
        return list(self.col.find(q, {"_id": 0}).sort([("handoff_priority", 1), ("created_at", -1)]))

    def find_session_by_visit(self, visit_id: str) -> Optional[dict[str, Any]]:
        return self.col.find_one({"visit_id": visit_id}, {"_id": 0}, sort=[("created_at", -1)])

    def all_sessions(self) -> list[dict[str, Any]]:
        return list(self.col.find({}, {"_id": 0}))

    def get_human_handoff_mongo_query(self) -> str:
        return """db.call_sessions.find(
  { routed_to_human: true },
  { _id: 0, session_id: 1, visit_id: 1, handoff_priority: 1, handoff_reason: 1, "decision_summary.one_line_reason": 1 }
).sort({ handoff_priority: 1, created_at: -1 });"""


def create_document_store(settings: Settings, jsonl_path: Optional[Path] = None) -> DocumentStore:
    if settings.mongo_uri:
        return MongoDocumentStore(settings.mongo_uri, settings.mongo_db_name)
    return LocalMongoDocumentStore(jsonl_path or settings.local_mongo_path)
