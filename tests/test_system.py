"""Pytest verification suite covering all assignment invariants."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.run_langsmith_traces import run_traces
from scripts.run_test_cases import run_all_test_cases
from src.campaign import load_mock_data, run_daily_campaign
from src.config import PROJECT_ROOT, get_settings
from src.db.document import LocalMongoDocumentStore
from src.db.relational import SQLiteRelationalStore, SlotConflictError
from src.graph.workflow import create_repair_graph
from src.rag.faq_engine import FAQEngine
from src.schemas import ExtractedVisitDetails


def test_all_eight_assignment_cases_pass() -> None:
    report = run_all_test_cases(force_mock=True, write_outputs=False)
    assert report["total"] == 8
    assert report["passed"] == 8, f"Failures: {[r for r in report['results'] if not r['passed']]}"


def test_jsonl_finetuning_samples_validate_against_schema() -> None:
    path = PROJECT_ROOT / "data" / "finetuning_samples.jsonl"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 10
    langs = set()
    for line in lines:
        obj = json.loads(line)
        assert "messages" in obj and len(obj["messages"]) == 3
        payload = json.loads(obj["messages"][2]["content"])
        parsed = ExtractedVisitDetails.model_validate(payload)
        langs.add(parsed.language_detected)
    assert {"en", "hi", "hinglish"}.issubset(langs)


def test_double_booking_blocked_at_database_layer(tmp_path: Path) -> None:
    settings = get_settings()
    mock_data = load_mock_data(settings)
    db = SQLiteRelationalStore(tmp_path / "db.sqlite")
    db.reset_and_seed(mock_data)

    db.assign_schedule_slot(
        visit_date=mock_data["visit_date"],
        technician_id="T1",
        slot_code="MORNING_09_12",
        visit_id="V_FIRST",
        customer_id="C001",
        source="BOOKED_CONFIRMED",
        appliance_type="AC",
        landmark="Landmark A",
        problem_summary="Not cooling",
        decision_reason="First assignment succeeds.",
    )
    with pytest.raises(SlotConflictError):
        db.assign_schedule_slot(
            visit_date=mock_data["visit_date"],
            technician_id="T1",
            slot_code="MORNING_09_12",
            visit_id="V_SECOND",
            customer_id="C004",
            source="BOOKED_CONFIRMED",
            appliance_type="AC",
            landmark="Landmark B",
            problem_summary="Duplicate slot",
            decision_reason="Must fail UNIQUE constraint.",
        )
    db.close()


def test_rag_answers_known_and_abstains_on_unknown() -> None:
    settings = get_settings()
    faq = FAQEngine(settings.kb_path, similarity_threshold=settings.rag_similarity_threshold)

    known = faq.answer("What is the AC general cleaning service charge?")
    assert known.answered is True
    assert "499" in known.answer
    assert known.escalate_to_human is False

    unknown = faq.answer("How much will the repair cost?")
    assert unknown.answered is False
    assert unknown.escalate_to_human is True
    assert "don't know" in unknown.answer.lower()

    off_topic = faq.answer("Do you repair rocket thrusters on Mars?")
    assert off_topic.answered is False
    assert off_topic.escalate_to_human is True


def test_full_10_visit_campaign_and_waitlist_invariants(tmp_path: Path) -> None:
    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "camp.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "camp.jsonl")
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)

    summary = run_daily_campaign(settings=settings, db=db, mongo=mongo, graph=graph)
    assert len(summary["visit_results"]) == 10
    assert len(summary["waitlist_results"]) == 4

    # Zero duplicate (technician_id, slot_code) pairs in final schedule
    pairs = [(r["technician_id"], r["slot_code"]) for r in summary["schedule_by_technician"]]
    assert len(pairs) == len(set(pairs))

    # Waitlist actually promoted freed slots
    promoted = [w for w in summary["waitlist_results"] if w["status"] == "PROMOTED"]
    assert len(promoted) >= 2

    # Human handoff MongoDB query finds urgent, unclear, wrong key, no answer
    handoff_visits = {d["visit_id"] for d in summary["human_handoffs"]}
    assert {"V005", "V006", "V008", "V009"}.issubset(handoff_visits)

    # DND customer persisted
    dnd_ids = {c["customer_id"] for c in summary["dnd_customers"]}
    assert "C010" in dnd_ids

    db.close()
    mongo.close()


def test_langsmith_trace_exporter_creates_success_and_error_traces() -> None:
    res = run_traces(failure_mode="db_double_booking")
    ok_path = Path(res["successful_trace_path"])
    fail_path = Path(res["failed_trace_path"])
    assert ok_path.exists() and fail_path.exists()
    ok_data = json.loads(ok_path.read_text(encoding="utf-8"))
    fail_data = json.loads(fail_path.read_text(encoding="utf-8"))
    assert ok_data["status"] == "success"
    assert fail_data["status"] == "error"
    assert fail_data["metadata"]["error_type"] == "SlotConflictError"
