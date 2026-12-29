"""FastAPI backend powering the interactive Voice AI Repair Agent demo dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator

from scripts.run_langsmith_traces import run_traces
from scripts.run_test_cases import run_all_test_cases
from src.campaign import run_daily_campaign
from src.config import PROJECT_ROOT, get_settings
from src.db.document import create_document_store
from src.db.relational import SlotConflictError, create_relational_store
from src.graph.workflow import create_repair_graph

_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _bootstrap()
    yield
    if "db" in _state:
        _state["db"].close()
    if "mongo" in _state:
        _state["mongo"].close()
    _state.clear()


app = FastAPI(title="HomeCare Voice AI Repair Agent", version="1.0.0", lifespan=lifespan)


def _bootstrap():
    if "graph" not in _state:
        settings = get_settings()
        db = create_relational_store(settings)
        mongo = create_document_store(settings)
        graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
        _state.update(settings=settings, db=db, mongo=mongo, graph=graph)
        # Seed once on startup if empty
        if not db.list_visits(settings.visit_date):
            _state["last_campaign"] = run_daily_campaign(settings=settings, db=db, mongo=mongo, graph=graph)


class SimulateCallRequest(BaseModel):
    visit_id: str = Field(default="V001", min_length=1, max_length=64)
    dtmf_sequence: list[str] = Field(default_factory=lambda: ["1"], max_length=10)
    customer_reply: str = Field(default="", max_length=2000)

    @field_validator("visit_id")
    @classmethod
    def validate_visit_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("visit_id must not be blank or whitespace-only.")
        return cleaned


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = PROJECT_ROOT / "web" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/docs/integration", response_class=HTMLResponse)
def integration_page() -> HTMLResponse:
    html_path = PROJECT_ROOT / "docs" / "integration_design.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/docs/flow", response_class=HTMLResponse)
def flow_page() -> HTMLResponse:
    html_path = PROJECT_ROOT / "docs" / "flow_diagram.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/docs/flow-diagram.svg")
def flow_svg() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "docs" / "flow_diagram.svg", media_type="image/svg+xml")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    _bootstrap()
    settings = _state["settings"]
    return {
        "status": "ok",
        "visit_date": settings.visit_date,
        "relational_backend": _state["db"].backend_name,
        "document_backend": _state["mongo"].backend_name,
        "llm_mode": _state["graph"].extractor.llm_mode,
    }


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    _bootstrap()
    settings = _state["settings"]
    db = _state["db"]
    mongo = _state["mongo"]
    graph = _state["graph"]
    visit_date = settings.visit_date
    return {
        "visit_date": visit_date,
        "relational_backend": db.backend_name,
        "document_backend": mongo.backend_name,
        "llm_mode": graph.extractor.llm_mode,
        "schedule_by_technician": db.get_tomorrow_schedule_by_technician(visit_date),
        "schedule_sql": db.get_schedule_demo_sql(visit_date),
        "visits": db.list_visits(visit_date),
        "waitlist": db.get_waitlist(visit_date),
        "call_responses": db.get_call_responses(),
        "dnd_customers": db.get_dnd_customers(),
        "human_handoffs": mongo.find_human_handoffs(visit_date),
        "mongo_query": mongo.get_human_handoff_mongo_query(),
        "sample_mongo_doc": mongo.find_session_by_visit("V001") or (mongo.all_sessions()[-1] if mongo.all_sessions() else None),
        "last_campaign": _state.get("last_campaign"),
    }


@app.post("/api/campaign/run")
def run_campaign() -> dict[str, Any]:
    _bootstrap()
    summary = run_daily_campaign(
        settings=_state["settings"],
        db=_state["db"],
        mongo=_state["mongo"],
        graph=_state["graph"],
    )
    _state["last_campaign"] = summary
    return summary


@app.post("/api/simulate")
def simulate_call(req: SimulateCallRequest) -> dict[str, Any]:
    _bootstrap()
    try:
        out = _state["graph"].run_visit(
            visit_id=req.visit_id.strip(),
            dtmf_sequence=[str(x).strip() for x in req.dtmf_sequence],
            customer_reply=req.customer_reply,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (SlotConflictError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "session_id": out.get("session_id"),
        "visit_id": out.get("visit_id"),
        "customer_name": out.get("customer_name"),
        "language_detected": out.get("language_detected", "en"),
        "attempts_used": out.get("attempts_used"),
        "call_outcome": out.get("call_outcome"),
        "final_status": out.get("final_status"),
        "assigned_technician_id": out.get("assigned_technician_id"),
        "assigned_slot_code": out.get("assigned_slot_code"),
        "alternative_slots": out.get("alternative_slots", []),
        "routed_to_human": out.get("routed_to_human", False),
        "handoff_priority": out.get("handoff_priority"),
        "handoff_reason": out.get("handoff_reason"),
        "dnd_opt_out": out.get("dnd_opt_out", False),
        "one_line_reason": out.get("one_line_reason"),
        "final_customer_message": out.get("final_customer_message"),
        "extracted_json": out.get("extracted_json"),
        "rag_interactions": out.get("rag_interactions", []),
        "transcript": out.get("transcript", []),
        "agent_logs": out.get("agent_logs", []),
        "llm_mode": out.get("llm_mode"),
    }


@app.post("/api/test-cases/run")
def api_run_test_cases() -> dict[str, Any]:
    return run_all_test_cases(write_outputs=True)


@app.post("/api/test-double-booking")
def api_test_double_booking() -> dict[str, Any]:
    _bootstrap()
    settings = _state["settings"]
    db = _state["db"]
    schedule = db.get_tomorrow_schedule_by_technician(settings.visit_date)
    if not schedule:
        return {"blocked": False, "message": "No scheduled slot exists yet. Run the 10-visit campaign first."}
    scheduled_ids = {r["visit_id"] for r in schedule}
    unscheduled = next(
        (v for v in db.list_visits(settings.visit_date) if v["visit_id"] not in scheduled_ids),
        None,
    )
    if not unscheduled:
        return {"blocked": False, "message": "No unscheduled visit available to probe UNIQUE slot conflict."}
    target = schedule[0]
    try:
        db.assign_schedule_slot(
            visit_date=settings.visit_date,
            technician_id=target["technician_id"],
            slot_code=target["slot_code"],
            visit_id=unscheduled["visit_id"],
            customer_id=unscheduled["customer_id"],
            source="BOOKED_CONFIRMED",
            appliance_type=unscheduled["appliance_type"],
            landmark="UI conflict check",
            problem_summary="Intentional double-booking test",
            decision_reason="Should be rejected by UNIQUE constraint.",
        )
        return {"blocked": False, "message": "ERROR: Duplicate slot was inserted!"}
    except SlotConflictError as exc:
        return {"blocked": True, "constraint": "UNIQUE (technician_id, visit_date, slot_code)", "message": str(exc)}


@app.post("/api/traces/run")
def api_run_traces() -> dict[str, Any]:
    return run_traces()
