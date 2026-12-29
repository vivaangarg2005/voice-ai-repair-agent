"""Pytest verification suite covering all core system invariants."""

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


def test_all_eight_core_scenarios_pass() -> None:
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


def test_settings_dynamic_env_and_campaign_visit_date_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISIT_DATE", "2030-01-15")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    s = get_settings()
    assert s.visit_date == "2030-01-15"
    assert s.resolve_llm_mode() == "mock_offline"

    db = SQLiteRelationalStore(tmp_path / "date.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "date.jsonl")
    graph = create_repair_graph(settings=s, relational_store=db, document_store=mongo)
    summary = run_daily_campaign(settings=s, db=db, mongo=mongo, graph=graph)

    assert summary["visit_date"] == "2030-01-15"
    assert len(db.list_visits("2030-01-15")) >= 10
    assert len(summary["schedule_by_technician"]) >= 1
    db.close()
    mongo.close()


def test_sqlite_check_constraints_and_thread_safety(tmp_path: Path) -> None:
    import concurrent.futures

    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "chk.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "chk.jsonl")
    db.reset_and_seed(load_mock_data(settings))

    with pytest.raises(sqlite3.IntegrityError):
        db.update_visit_status("V001", status="TOTALLY_BOGUS_STATUS", priority="FAKE_PRIO")
    with pytest.raises(sqlite3.IntegrityError):
        db.record_call_response(
            session_id="S",
            visit_id="V001",
            customer_id="C001",
            attempt_number=1,
            dtmf_digit="1",
            response_type="BOGUS",
            agent_reply="hi",
            idempotency_key="bogus-chk",
        )

    # Concurrent reads/writes on shared SQLite + LocalMongoDocumentStore must succeed cleanly
    def write_session(i: int) -> None:
        db.record_call_response(
            session_id=f"CONC-{i}",
            visit_id="V001",
            customer_id="C001",
            attempt_number=i + 1,
            dtmf_digit="1",
            response_type="CONFIRMED",
            agent_reply=f"ok {i}",
            idempotency_key=f"conc-{i}",
        )
        mongo.save_call_session(
            {
                "session_id": f"CONC-{i}",
                "visit_id": "V001",
                "customer_id": "C001",
                "visit_date": settings.visit_date,
                "routed_to_human": i % 2 == 0,
                "handoff_priority": "P2_UNCLEAR" if i % 2 == 0 else None,
                "created_at": f"2026-12-29T10:00:{i:02d}+00:00",
                "transcript": [],
                "agent_logs": [],
            }
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(write_session, range(12)))

    assert len(db.get_call_responses("V001")) == 12
    assert len(mongo.all_sessions()) == 12
    handoffs = mongo.find_human_handoffs(settings.visit_date)
    created_times = [h["created_at"] for h in handoffs]
    assert created_times == sorted(created_times, reverse=True)

    db.close()
    mongo.close()


def test_workflow_cancel_language_empty_reschedule_and_extractor_breaker(tmp_path: Path) -> None:
    from src.llm.extractor import DetailExtractor

    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "wf2.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "wf2.jsonl")
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
    db.reset_and_seed(load_mock_data(settings))

    # V003 Hinglish cancel must persist language_detected="hinglish" in MongoDB
    graph.run_visit(
        visit_id="V003",
        dtmf_sequence=["2"],
        customer_reply="Kal ghar par koi nahi rahega, please cancel kar dijiye.",
    )
    assert mongo.find_session_by_visit("V003")["language_detected"] == "hinglish"

    # DTMF 3 with empty reply must route to human instead of silently rescheduling to old slot
    empty_resched = graph.run_visit(visit_id="V004", dtmf_sequence=["3"], customer_reply="")
    assert empty_resched["final_status"] == "HUMAN_HANDOFF_UNCLEAR"
    assert empty_resched["routed_to_human"] is True
    assert empty_resched.get("assigned_technician_id") is None

    # Extractor: dict return validated; None return falls back cleanly; circuit breaker opens after 2 errors
    class FakeChain:
        def __init__(self, responses):
            self.responses = list(responses)
            self.calls = 0

        def invoke(self, _inp):
            val = self.responses[self.calls]
            self.calls += 1
            if isinstance(val, Exception):
                raise val
            return val

    ext = DetailExtractor(settings)
    ext.llm_mode = "fake:test"
    ext._structured_chain = FakeChain([{"customer_intent": "CONFIRM", "language_detected": "en"}])
    res_dict, mode_dict = ext.extract(customer_reply="Morning 9 to 12", appliance_type="AC", dtmf_intent="CONFIRM")
    assert res_dict.slot_code == "MORNING_09_12" and mode_dict == "fake:test"

    ext._structured_chain = FakeChain([None])
    _, mode_none = ext.extract(customer_reply="Morning 9 to 12", appliance_type="AC", dtmf_intent="CONFIRM")
    assert mode_none == "fake:test->fallback_guardrail"

    failing = FakeChain([RuntimeError("503"), RuntimeError("503"), RuntimeError("should not be called")])
    ext._structured_chain = failing
    ext._consecutive_failures = 0
    ext._circuit_open_until = 0.0
    ext.extract(customer_reply="AC issue", appliance_type="AC", dtmf_intent="CONFIRM")
    ext.extract(customer_reply="AC issue", appliance_type="AC", dtmf_intent="CONFIRM")
    _, mode_open = ext.extract(customer_reply="AC issue", appliance_type="AC", dtmf_intent="CONFIRM")
    assert mode_open == "fake:test->circuit_open_guardrail"
    assert failing.calls == 2

    db.close()
    mongo.close()


def test_extended_guardrails_and_rag_round2() -> None:
    # Negated / past-tense cancel false positives
    assert deterministic_extract("Actually do not cancel my visit, I will be home").customer_intent != "CANCEL"
    assert deterministic_extract("Cancel mat karna, please confirm morning 9 to 12").customer_intent != "CANCEL"
    past = deterministic_extract("Aaj dopahar ko ghar par nahi tha, kal subah 9 se 12 bhejo")
    assert past.customer_intent != "CANCEL" and past.slot_code == "MORNING_09_12"

    # Hazards & Hinglish language detection & non-landmark parts
    sc = deterministic_extract("There is a short-circuit in my washing machine")
    assert sc.is_urgent is True and "short circuit" in (sc.appliance_problem or "").lower()

    fire_hi = deterministic_extract("Mere microwave mein aag lag gayi")
    assert fire_hi.is_urgent is True and fire_hi.language_detected == "hinglish"

    dnd_hi = deterministic_extract("Mujhe phone mat karo please")
    assert dnd_hi.dnd_requested is True and dnd_hi.language_detected == "hinglish"

    plug = deterministic_extract("My AC has a burnt smell near the plug")
    assert plug.is_urgent is True and plug.address_landmark is None

    # Hinglish / English problems & reschedule & ask-question precedence
    assert deterministic_extract("Mera AC thanda nahi ho raha").appliance_problem == "Not cooling properly"
    assert deterministic_extract("AC kaam nahi kar raha hai").appliance_problem == "Appliance not working"
    assert deterministic_extract("AC se pani gir raha hai").appliance_problem == "Water dripping from unit"
    assert deterministic_extract("Washing machine not spinning").appliance_problem == "Not spinning properly"
    assert deterministic_extract("Geyser heating element broken").appliance_problem == "Heating element faulty"
    assert deterministic_extract("Please reschedule to evening 3 to 6").customer_intent == "RESCHEDULE"
    sample7 = deterministic_extract("Microwave garam nahi kar raha, Rajendra Place Patel Chest ke paas. How much will the repair cost?")
    assert sample7.customer_intent == "ASK_QUESTION"

    # RAG round 2: cash, visiting fee, RO replacement cost, Hinglish unknown repair quotes
    faq = FAQEngine(get_settings().kb_path, similarity_threshold=get_settings().rag_similarity_threshold)
    cash = faq.answer("Do you accept cash?")
    assert cash.answered is True and "cash" in cash.answer.lower()
    visiting = faq.answer("What is the visiting fee?")
    assert visiting.answered is True and "199" in visiting.answer
    ro_rep = faq.answer("What is the RO filter replacement cost?")
    assert ro_rep.answered is False and ro_rep.escalate_to_human is True and "199" in ro_rep.answer
    gas_hi = faq.answer("Mera AC gas refill kitna kharcha hoga?")
    assert gas_hi.answered is False and gas_hi.escalate_to_human is True and "repair cost" in (gas_hi.escalation_reason or "").lower()
    marammat = faq.answer("Mere fridge ki marammat ka kharcha kitna hoga?")
    assert marammat.answered is False and marammat.escalate_to_human is True and "repair cost" in (marammat.escalation_reason or "").lower()
    # Off-topic still abstains
    assert faq.answer("Do you fix dishwashers?").answered is False
    assert faq.answer("Can I get a refund?").answered is False


def test_round3_rag_guardrails_dnd_mongo_and_workflow(tmp_path: Path) -> None:
    # 1. RAG false-positive fix, synonym recall, Devanagari recall & snippet selection
    faq = FAQEngine(get_settings().kb_path, similarity_threshold=get_settings().rag_similarity_threshold)
    assert faq.answer("Do you offer refunds or discounts?").answered is False
    assert faq.answer("What are your timings?").answered is True
    assert faq.answer("How can I pay?").answered is True
    assert faq.answer("Do you work on Sundays?").answered is True
    assert faq.answer("What is your DND policy?").answered is True
    assert "349" in faq.answer("What is the charge for geyser servicing?").answer
    assert "299" in faq.answer("What is the charge for fridge tune-up?").answer
    assert faq.answer("What is the price of AC gas refilling?").escalate_to_human is True
    assert faq.answer("How much is a new compressor?").escalate_to_human is True
    wm_hi = faq.answer("वाशिंग मशीन क्लीनिंग प्राइस?")
    assert wm_hi.answered is True and "349" in wm_hi.answer
    assert faq.answer("कैंसिल करने का कोई चार्ज है?").answered is True
    assert faq.answer("मेरे एसी की मरम्मत का खर्च कितना होगा?").escalate_to_human is True

    # 2. Disjunctive multi-slot, out-of-range times, benign/negated hazards, cancel overrides, exclamations
    for ambiguous_txt in ("Morning or evening works", "9 to 12 or 12 to 3", "Call me after 5 pm", "Come before noon tomorrow"):
        res = deterministic_extract(ambiguous_txt)
        assert res.is_ambiguous is True and res.slot_code is None

    assert deterministic_extract("I have a fire alarm next to the fridge, fridge not cooling").is_urgent is False
    assert deterministic_extract("Fridge se smoke nahi aa raha, sirf door loose hai").is_urgent is False
    assert deterministic_extract("No burning smell, just cooling issue").is_urgent is False
    assert deterministic_extract("Actually I will be travelling tomorrow").customer_intent == "CANCEL"
    assert deterministic_extract("Please cancel my appointment tomorrow").customer_intent == "CANCEL"
    assert deterministic_extract("My washing machine is not draining water").appliance_problem == "Drainage issue (not draining water)"
    assert deterministic_extract("Shocked by the high price of repair!").customer_question is None

    # 3. Direct mark_customer_dnd releases scheduled slots & halts active visits
    settings = replace(get_settings(), llm_provider="mock")
    db = SQLiteRelationalStore(tmp_path / "r3.sqlite")
    mongo = LocalMongoDocumentStore(tmp_path / "r3.jsonl")
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
    run_daily_campaign(settings=settings, db=db, mongo=mongo, graph=graph)

    db.mark_customer_dnd("C002", "direct opt-out")
    assert all(r["visit_id"] != "V002" for r in db.get_tomorrow_schedule_by_technician(settings.visit_date))
    assert db.get_visit_context("V002")["status"] == "DND_OPT_OUT"

    # 4. find_session_by_visit returns newest created_at (matching MongoDocumentStore)
    mongo.save_call_session(
        {"session_id": "OLD-SES", "visit_id": "V099", "customer_id": "C001", "visit_date": settings.visit_date, "created_at": "2026-12-29T01:00:00+00:00", "routed_to_human": False, "transcript": [], "agent_logs": []}
    )
    mongo.save_call_session(
        {"session_id": "NEW-SES", "visit_id": "V099", "customer_id": "C001", "visit_date": settings.visit_date, "created_at": "2026-12-29T09:00:00+00:00", "routed_to_human": False, "transcript": [], "agent_logs": []}
    )
    mongo.save_call_session(
        {"session_id": "BACKFILLED-OLDER", "visit_id": "V099", "customer_id": "C001", "visit_date": settings.visit_date, "created_at": "2026-12-29T02:00:00+00:00", "routed_to_human": False, "transcript": [], "agent_logs": []}
    )
    assert mongo.find_session_by_visit("V099")["session_id"] == "NEW-SES"

    # 5. DTMF 2 contradicted by "do not cancel" pauses cancellation for human check
    conflict = graph.run_visit(visit_id="V001", dtmf_sequence=["2"], customer_reply="Actually do not cancel, confirm morning 9 to 12")
    assert conflict["final_status"] == "HUMAN_HANDOFF_UNCLEAR"
    assert conflict["routed_to_human"] is True

    # 6. OVERRIDE_CANCEL still answers accompanying cancellation-fee FAQ via RAG
    c3_faq = graph.run_visit(visit_id="V007", dtmf_sequence=["1"], customer_reply="Actually, I will not be home. Is there a cancellation fee?")
    assert c3_faq["final_status"] == "CANCELLED"
    assert c3_faq["rag_interactions"] and c3_faq["rag_interactions"][0]["answered"] is True
    assert "free of charge" in (c3_faq["final_customer_message"] or "").lower()

    # 7. Postgres schema migration guard & thread-safe tx helper presence
    pg_schema = (PROJECT_ROOT / "db" / "postgres" / "schema.sql").read_text(encoding="utf-8")
    assert "ALTER TABLE waitlist ADD COLUMN IF NOT EXISTS allow_alternate_slot" in pg_schema

    db.close()
    mongo.close()


def test_round4_validation_and_rag_polish() -> None:
    from fastapi.testclient import TestClient
    from app import app

    with pytest.raises(ValueError, match="RAG_SIMILARITY_THRESHOLD"):
        Settings(rag_similarity_threshold=1.5)
    with pytest.raises(ValueError, match="MAX_WRONG_KEY_RETRIES"):
        Settings(max_wrong_key_retries=0)
    with pytest.raises(ValueError, match="MAX_NO_ANSWER_RETRIES"):
        Settings(max_no_answer_retries=0)

    faq = FAQEngine(get_settings().kb_path, similarity_threshold=get_settings().rag_similarity_threshold)
    assert faq.answer("do you come on weekends?").answered is True
    assert faq.answer("the service").answered is False

    with TestClient(app) as client:
        assert client.get("/healthz").json()["status"] == "ok"
        assert client.post("/api/simulate", json={"visit_id": "   ", "dtmf_sequence": ["1"], "customer_reply": ""}).status_code == 422
