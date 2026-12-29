"""Pytest verification suite covering all assignment invariants."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.run_langsmith_traces import run_traces
from scripts.run_test_cases import run_all_test_cases
from src.campaign import load_mock_data, run_daily_campaign
from src.config import PROJECT_ROOT, Settings, get_settings, is_configured_secret
from src.db.document import LocalMongoDocumentStore
from src.db.relational import SQLiteRelationalStore, SlotConflictError
from src.graph.workflow import create_repair_graph
from src.llm.guardrails import apply_safety_backstop, deterministic_extract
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
        visit_id="V001",
        customer_id="C001",
        source="BOOKED_CONFIRMED",
        appliance_type="AC",
        landmark="Landmark A",
        problem_summary="Not cooling",
        decision_reason="First assignment succeeds.",
    )
    with pytest.raises(SlotConflictError, match="Double-booking blocked"):
        db.assign_schedule_slot(
            visit_date=mock_data["visit_date"],
            technician_id="T1",
            slot_code="MORNING_09_12",
            visit_id="V004",
            customer_id="C004",
            source="BOOKED_CONFIRMED",
            appliance_type="AC",
            landmark="Landmark B",
            problem_summary="Duplicate slot",
            decision_reason="Must fail UNIQUE constraint.",
        )
    # Nonexistent visit_id must raise IntegrityError (FK guard), NOT masquerade as double-booking
    with pytest.raises(sqlite3.IntegrityError):
        db.assign_schedule_slot(
            visit_date=mock_data["visit_date"],
            technician_id="T1",
            slot_code="EVENING_15_18",
            visit_id="V_DOES_NOT_EXIST",
            customer_id="C001",
            source="BOOKED_CONFIRMED",
            appliance_type="AC",
            landmark="Invalid FK",
            problem_summary="Invalid FK",
            decision_reason="Must fail FK constraint.",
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


def test_resimulation_releases_stale_slot_and_reconfirms_without_self_conflict(tmp_path: Path) -> None:
    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "resim.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "resim.jsonl")
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
    run_daily_campaign(settings=settings, db=db, mongo=mongo, graph=graph)

    # Re-confirming an already-scheduled visit must not collide with itself
    reconfirm = graph.run_visit(
        visit_id="V002",
        dtmf_sequence=["1"],
        customer_reply="Washing machine drainage leak, afternoon 12 to 3 PM.",
    )
    assert reconfirm["final_status"] == "CONFIRMED"
    assert reconfirm["assigned_technician_id"] == "T2"
    assert reconfirm["assigned_slot_code"] == "AFTERNOON_12_15"

    # Cancelling an already-scheduled visit MUST remove it from final_schedule
    cancelled = graph.run_visit(visit_id="V001", dtmf_sequence=["2"], customer_reply="cancel")
    assert cancelled["final_status"] == "CANCELLED"
    assert all(r["visit_id"] != "V001" for r in db.get_tomorrow_schedule_by_technician(settings.visit_date))

    db.close()
    mongo.close()


def test_safety_interrupt_triggers_on_cancel_wrong_key_and_no_answer(tmp_path: Path) -> None:
    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "safety.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "safety.jsonl")
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
    db.reset_and_seed(load_mock_data(settings))

    for visit_id, dtmf in (("V003", ["2"]), ("V005", ["7"]), ("V006", ["no_answer"])):
        out = graph.run_visit(
            visit_id=visit_id,
            dtmf_sequence=dtmf,
            customer_reply="Fridge se burning smell aur smoke aa rahi hai!",
        )
        assert out["handoff_priority"] == "P0_SAFETY"
        assert out["final_status"] == "HUMAN_HANDOFF_URGENT"
        assert out["routed_to_human"] is True
        assert out["language_detected"] == "hinglish"
        assert "112" in (out["final_customer_message"] or "")

    db.close()
    mongo.close()


def test_single_wrong_key_reports_once_and_offtopic_rag_reason(tmp_path: Path) -> None:
    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "misc.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "misc.jsonl")
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
    db.reset_and_seed(load_mock_data(settings))

    one_wrong = graph.run_visit(visit_id="V005", dtmf_sequence=["7"], customer_reply="")
    assert "once" in one_wrong["final_customer_message"].lower()
    assert "twice" not in one_wrong["final_customer_message"].lower()

    off_topic = graph.run_visit(
        visit_id="V005",
        dtmf_sequence=["1"],
        customer_reply="Do you repair rocket thrusters on Mars?",
    )
    assert off_topic["final_status"] == "HUMAN_HANDOFF_FAQ"
    assert "repair cost" not in off_topic["one_line_reason"].lower()

    amb_faq = graph.run_visit(
        visit_id="V008",
        dtmf_sequence=["3"],
        customer_reply="Come sometime after lunch, maybe. What is the cancellation fee?",
    )
    assert amb_faq["final_status"] == "HUMAN_HANDOFF_UNCLEAR"
    assert amb_faq["final_customer_message"]
    assert "free of charge" in amb_faq["final_customer_message"].lower()

    db.close()
    mongo.close()


def test_rag_appliance_specificity_and_mixed_repair_abstention() -> None:
    settings = get_settings()
    faq = FAQEngine(settings.kb_path, similarity_threshold=settings.rag_similarity_threshold)

    wm = faq.answer("What is the washing machine cleaning service charge?")
    assert wm.answered is True and "349" in wm.answer

    ro = faq.answer("What is the RO filter check-up price?")
    assert ro.answered is True and "199" in ro.answer and "RO" in ro.answer

    mw = faq.answer("What is the microwave check-up charge?")
    assert mw.answered is True and "249" in mw.answer

    upi = faq.answer("Do you accept UPI?")
    assert upi.answered is True and "UPI" in upi.answer

    mixed = faq.answer("What is the inspection fee and total repair cost?")
    assert mixed.answered is False and mixed.escalate_to_human is True
    assert "199" in mixed.answer and "don't know" in mixed.answer.lower()

    fix_q = faq.answer("How much will it cost to fix my fridge?")
    assert fix_q.answered is False and fix_q.escalate_to_human is True


def test_multilingual_guardrails_and_backstop_invariants() -> None:
    hi = deterministic_extract("मेरे एसी से पानी टपक रहा है, ग्रीन पार्क मार्केट के सामने, कृपया शाम 3 से 6 बजे का स्लॉट दे दीजिए।")
    assert hi.address_landmark == "ग्रीन पार्क मार्केट के सामने"
    assert hi.slot_code == "EVENING_15_18"

    hhmm = deterministic_extract("AC not cooling, near Sector 3 Park, 09:00 - 12:00")
    assert hhmm.address_landmark == "Sector 3 Park"
    assert hhmm.slot_code == "MORNING_09_12"

    neg = deterministic_extract("Do not come in the morning, come in the evening")
    assert neg.customer_intent != "CANCEL"
    assert neg.slot_code == "EVENING_15_18"

    hedged = deterministic_extract("Come at 9 to 12 morning, maybe")
    assert hedged.is_ambiguous is True and hedged.slot_code is None

    food_smell = deterministic_extract("Fridge se khane ki badbu aa rahi hai")
    assert food_smell.is_urgent is False

    shock = deterministic_extract("Geyser se jhatka lag raha hai")
    assert shock.is_urgent is True and "electric shock" in (shock.appliance_problem or "").lower()

    gas = deterministic_extract("Gas leak from stove")
    assert gas.is_urgent is True and "gas leak" in (gas.appliance_problem or "").lower()

    assert deterministic_extract("Nobody will be at home tomorrow").customer_intent == "CANCEL"
    assert deterministic_extract("I am not home tomorrow").customer_intent == "CANCEL"

    llm_urgent = ExtractedVisitDetails(customer_intent="URGENT_SAFETY", is_urgent=True, urgency_reason="Smoke detected by LLM")
    safe = apply_safety_backstop(llm_urgent, "Please cancel my visit, I will not be home, maybe")
    assert safe.customer_intent == "URGENT_SAFETY"
    assert safe.is_urgent is True
    assert safe.is_ambiguous is False


def test_parity_placeholders_zone_alternatives_and_pg_schema(tmp_path: Path) -> None:
    assert is_configured_secret("your_gemini_api_key_here") is False
    assert is_configured_secret("your_langsmith_api_key_here") is False
    assert Settings(llm_provider="auto", gemini_api_key="your_gemini_api_key_here", openai_api_key="").resolve_llm_mode() == "mock_offline"

    pg_schema = (PROJECT_ROOT / "db" / "postgres" / "schema.sql").read_text(encoding="utf-8")
    assert "allow_alternate_slot" in pg_schema

    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "parity.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "parity.jsonl")
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
    run_daily_campaign(settings=settings, db=db, mongo=mongo, graph=graph)

    dnd = db.get_dnd_customers()
    assert dnd and dnd[0]["dnd_opt_out"] is True
    assert all(t["active"] is True for t in db.get_technicians())

    # North-zone AC customer should prefer T3 (North) over T1 (South) when both are open in EVENING_15_18
    db.release_schedule_slot("V004")  # frees T1 EVENING_15_18; T3 EVENING_15_18 is already free
    alts = db.find_alternative_slots(settings.visit_date, "AC", exclude_slot="MORNING_09_12", preferred_zone="North")
    evening_alt = next(a for a in alts if a["slot_code"] == "EVENING_15_18")
    assert evening_alt["technician_id"] == "T3"

    db.close()
    mongo.close()
