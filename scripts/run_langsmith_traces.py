"""Runs & exports 2 LangSmith traces: 1 successful run + 1 controlled failed run.

If LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set in `.env`, LangSmith automatically
uploads both runs (with full LangGraph -> LangChain -> RAG spans) and prints live URLs.
Regardless of key presence, local JSON span snapshots are saved to `outputs/traces/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.campaign import load_mock_data
from src.config import get_settings, is_configured_secret
from src.db.document import LocalMongoDocumentStore
from src.db.relational import SQLiteRelationalStore
from src.graph.workflow import create_repair_graph


class LocalSpanRecorder(BaseCallbackHandler):
    """Captures node/LLM span hierarchy locally for transparent inspection."""

    def __init__(self, trace_name: str) -> None:
        self.trace_name = trace_name
        self.trace_id = str(uuid.uuid4())
        self.spans: list[dict[str, Any]] = []
        self._open: dict[str, dict[str, Any]] = {}

    def on_chain_start(self, serialized: dict[str, Any], inputs: dict[str, Any], *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        span = {
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "name": name,
            "type": "chain",
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "_t0": time.perf_counter(),
        }
        self._open[str(run_id)] = span
        self.spans.append(span)

    def on_chain_end(self, outputs: Any, *, run_id: Any, **kwargs: Any) -> None:
        span = self._open.pop(str(run_id), None)
        if span:
            span["status"] = "success"
            span["latency_ms"] = round((time.perf_counter() - span.pop("_t0")) * 1000, 2)
            if isinstance(outputs, dict):
                span["output_keys"] = sorted(outputs.keys())

    def on_chain_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        span = self._open.pop(str(run_id), None)
        if span:
            span["status"] = "error"
            span["error_type"] = type(error).__name__
            span["error_message"] = str(error)
            span["latency_ms"] = round((time.perf_counter() - span.pop("_t0")) * 1000, 2)

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        span = {
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "name": kwargs.get("name") or "llm_call",
            "type": "llm",
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "_t0": time.perf_counter(),
        }
        self._open[str(run_id)] = span
        self.spans.append(span)

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        span = self._open.pop(str(run_id), None)
        if span:
            span["status"] = "success"
            span["latency_ms"] = round((time.perf_counter() - span.pop("_t0")) * 1000, 2)

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        span = self._open.pop(str(run_id), None)
        if span:
            span["status"] = "error"
            span["error_type"] = type(error).__name__
            span["error_message"] = str(error)
            span["latency_ms"] = round((time.perf_counter() - span.pop("_t0")) * 1000, 2)

    def to_dict(self, *, status: str, langsmith_uploaded: bool, project: str, extra: dict[str, Any]) -> dict[str, Any]:
        for s in self.spans:
            s.pop("_t0", None)
        return {
            "trace_name": self.trace_name,
            "trace_id": self.trace_id,
            "langsmith_project": project,
            "langsmith_uploaded": langsmith_uploaded,
            "status": status,
            "span_count": len(self.spans),
            "metadata": extra,
            "spans": self.spans,
        }


def run_traces(failure_mode: str = "db_double_booking") -> dict[str, Any]:
    settings = get_settings()
    mock_data = load_mock_data(settings)
    traces_dir = settings.outputs_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    langsmith_enabled = bool(
        is_configured_secret(os.getenv("LANGSMITH_API_KEY", ""))
        and os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    )

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        db = SQLiteRelationalStore(tmp / "traces.db")
        db.reset_and_seed(mock_data)
        mongo = LocalMongoDocumentStore(tmp / "traces.jsonl")
        graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)

        try:
            # ── 1. Successful Trace (Happy Path: Hinglish + RAG FAQ ₹499 + Scheduled T1) ──
            ok_rec = LocalSpanRecorder("successful_voice_visit_V001")
            v1 = mock_data["visits"][0]
            ctx1 = db.get_visit_context("V001")
            ok_state = {
                "session_id": f"TRACE-OK-{uuid.uuid4().hex[:6]}",
                "visit_id": ctx1["visit_id"],
                "customer_id": ctx1["customer_id"],
                "customer_name": ctx1["customer_name"],
                "phone": ctx1["phone"],
                "visit_date": ctx1["visit_date"],
                "zone": ctx1["zone"],
                "appliance_type": ctx1["appliance_type"],
                "reported_issue": ctx1.get("reported_issue") or "",
                "requested_slot_code": ctx1["requested_slot_code"],
                "original_tech_id": ctx1.get("original_tech_id"),
                "customer_landmark_default": ctx1.get("customer_landmark"),
                "dtmf_sequence": v1["simulation"]["dtmf_sequence"],
                "customer_reply": v1["simulation"]["customer_reply"],
                "rag_interactions": [],
                "transcript": [],
                "agent_logs": [],
                "alternative_slots": [],
                "routed_to_human": False,
                "dnd_opt_out": False,
                "llm_mode": graph.extractor.llm_mode,
            }
            ok_out = graph.graph.invoke(
                ok_state,
                config={
                    "run_name": "SUCCESSFUL_TRACE_V001_HAPPY_PATH",
                    "tags": ["assignment-trace", "status:success", "V001"],
                    "callbacks": [ok_rec],
                },
            )
            ok_doc = ok_rec.to_dict(
                status="success",
                langsmith_uploaded=langsmith_enabled,
                project=settings.langsmith_project,
                extra={
                    "visit_id": "V001",
                    "llm_mode": ok_out.get("llm_mode", graph.extractor.llm_mode),
                    "final_status": ok_out.get("final_status"),
                    "assigned_technician_id": ok_out.get("assigned_technician_id"),
                    "assigned_slot_code": ok_out.get("assigned_slot_code"),
                    "rag_answered": bool(ok_out.get("rag_interactions") and ok_out["rag_interactions"][0].get("answered")),
                    "one_line_reason": ok_out.get("one_line_reason"),
                },
            )
            (traces_dir / "successful_trace.json").write_text(
                json.dumps(ok_doc, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            # ── 2. Failed Trace (Controlled Failure: UNIQUE Constraint Double-Booking OR Parse Error) ──
            fail_rec = LocalSpanRecorder(f"failed_voice_visit_{failure_mode}")
            ctx4 = db.get_visit_context("V004")
            fail_state = {
                "session_id": f"TRACE-FAIL-{uuid.uuid4().hex[:6]}",
                "visit_id": ctx4["visit_id"],
                "customer_id": ctx4["customer_id"],
                "customer_name": ctx4["customer_name"],
                "phone": ctx4["phone"],
                "visit_date": ctx4["visit_date"],
                "zone": ctx4["zone"],
                "appliance_type": ctx4["appliance_type"],
                "reported_issue": ctx4.get("reported_issue") or "",
                "requested_slot_code": ctx4["requested_slot_code"],
                "original_tech_id": ctx4.get("original_tech_id"),
                "customer_landmark_default": ctx4.get("customer_landmark"),
                "dtmf_sequence": ["1"],
                "customer_reply": "AC cooling nahi ho raha, Green Park ke samne, subah 9 se 12 baje.",
                "force_failure": failure_mode,
                "rag_interactions": [],
                "transcript": [],
                "agent_logs": [],
                "alternative_slots": [],
                "routed_to_human": False,
                "dnd_opt_out": False,
                "llm_mode": graph.extractor.llm_mode,
            }
            error_type = ""
            error_msg = ""
            try:
                graph.graph.invoke(
                    fail_state,
                    config={
                        "run_name": f"FAILED_TRACE_V004_{failure_mode.upper()}",
                        "tags": ["assignment-trace", "status:error", failure_mode],
                        "callbacks": [fail_rec],
                    },
                )
            except Exception as exc:
                error_type = type(exc).__name__
                error_msg = str(exc)

            fail_doc = fail_rec.to_dict(
                status="error",
                langsmith_uploaded=langsmith_enabled,
                project=settings.langsmith_project,
                extra={
                    "visit_id": "V004",
                    "failure_mode": failure_mode,
                    "error_type": error_type,
                    "error_message": error_msg,
                    "root_cause": (
                        "Attempted to double-book technician T1 on MORNING_09_12 already occupied by V001; "
                        "rejected atomically by UNIQUE (technician_id, visit_date, slot_code)."
                        if failure_mode == "db_double_booking"
                        else "LLM returned invalid schema payload missing required enum field; rejected by Pydantic validator."
                    ),
                    "remediation": (
                        "In normal execution, decision_agent catches SlotConflictError, computes open alternative slots, "
                        "and escalates gracefully to human_handoff without crashing."
                        if failure_mode == "db_double_booking"
                        else "In normal execution, extractor retries once and falls back to deterministic safety guardrails."
                    ),
                },
            )
            (traces_dir / "failed_trace.json").write_text(
                json.dumps(fail_doc, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        finally:
            db.close()
            mongo.close()

    return {
        "langsmith_uploaded": langsmith_enabled,
        "project": settings.langsmith_project,
        "successful_trace_path": str(traces_dir / "successful_trace.json"),
        "failed_trace_path": str(traces_dir / "failed_trace.json"),
        "successful_summary": ok_doc["metadata"],
        "failed_summary": fail_doc["metadata"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--failure-mode", choices=["db_double_booking", "llm_parse_error"], default="db_double_booking")
    args = parser.parse_args()
    res = run_traces(args.failure_mode)
    print(f"LangSmith Cloud Upload: {'ENABLED -> project ' + res['project'] if res['langsmith_uploaded'] else 'LOCAL ONLY (set LANGSMITH_API_KEY + LANGSMITH_TRACING=true in .env to upload)'}")
    print(f"Successful trace saved: {res['successful_trace_path']} -> {res['successful_summary']['final_status']}")
    print(f"Failed trace saved:     {res['failed_trace_path']} -> {res['failed_summary']['error_type']}: {res['failed_summary']['error_message']}")
