"""Campaign orchestrator: runs all 10 visits, fills freed slots from waitlist, outputs summaries."""

from __future__ import annotations

import json
from typing import Any

from src.config import Settings
from src.db.document import DocumentStore
from src.db.relational import RelationalStore
from src.graph.workflow import RepairVoiceGraph


def load_mock_data(settings: Settings) -> dict[str, Any]:
    return json.loads(settings.mock_data_path.read_text(encoding="utf-8"))


def fill_waitlist_slots(db: RelationalStore, visit_date: str) -> list[dict[str, Any]]:
    """Fill freed technician slots from the waiting list respecting skill, zone, slot & priority."""
    decisions: list[dict[str, Any]] = []
    for entry in db.get_waitlist(visit_date):
        if entry["status"] != "WAITING":
            decisions.append(
                {
                    "waitlist_id": entry["waitlist_id"],
                    "customer_name": entry["customer_name"],
                    "status": entry["status"],
                    "one_line_reason": f"Skipped {entry['waitlist_id']} (status={entry['status']}).",
                }
            )
            continue

        if entry.get("dnd_opt_out"):
            decisions.append(
                {
                    "waitlist_id": entry["waitlist_id"],
                    "customer_name": entry["customer_name"],
                    "status": "DND_OPT_OUT",
                    "one_line_reason": "Skipped waitlist customer due to Do-Not-Call (DND) flag.",
                }
            )
            continue

        pref_slot = entry["preferred_slot_code"]
        tech = db.find_available_technician(
            visit_date,
            entry["appliance_type"],
            pref_slot,
            preferred_zone=entry["zone"],
        )
        chosen_slot = pref_slot

        if tech is None and entry.get("allow_alternate_slot"):
            alts = db.find_alternative_slots(
                visit_date,
                entry["appliance_type"],
                exclude_slot=pref_slot,
                preferred_zone=entry["zone"],
            )
            if alts:
                chosen_slot = alts[0]["slot_code"]
                tech = {"technician_id": alts[0]["technician_id"], "full_name": alts[0]["technician_name"], "primary_zone": alts[0]["zone"]}

        if tech is None:
            qualifier = (
                "no open slots left tomorrow"
                if entry.get("allow_alternate_slot")
                else "strict slot preference"
            )
            reason = (
                f"Preferred {pref_slot} is full for {entry['appliance_type']} "
                f"({qualifier}); retained on priority waitlist."
            )
            decisions.append(
                {
                    "waitlist_id": entry["waitlist_id"],
                    "customer_name": entry["customer_name"],
                    "appliance_type": entry["appliance_type"],
                    "preferred_slot": pref_slot,
                    "status": "WAITING",
                    "technician_id": None,
                    "assigned_slot": None,
                    "one_line_reason": reason,
                }
            )
            continue

        zone_note = (
            f"{entry['zone']} zone"
            if tech["primary_zone"] == entry["zone"]
            else f"cross-zone fallback: {tech['primary_zone']} tech for {entry['zone']} customer"
        )
        reason = (
            f"Promoted {entry['waitlist_id']} (rank #{entry['priority_rank']}) into freed "
            f"{tech['technician_id']} ({tech['full_name']}) {chosen_slot} slot matching {entry['appliance_type']} & {zone_note}."
        )
        promoted_visit_id = db.promote_waitlist_entry(
            waitlist_entry=entry,
            technician_id=tech["technician_id"],
            slot_code=chosen_slot,
            visit_date=visit_date,
            decision_reason=reason,
        )
        decisions.append(
            {
                "waitlist_id": entry["waitlist_id"],
                "promoted_visit_id": promoted_visit_id,
                "customer_name": entry["customer_name"],
                "appliance_type": entry["appliance_type"],
                "preferred_slot": pref_slot,
                "status": "PROMOTED",
                "technician_id": tech["technician_id"],
                "assigned_slot": chosen_slot,
                "one_line_reason": reason,
            }
        )
    return decisions


def run_daily_campaign(
    *,
    settings: Settings,
    db: RelationalStore,
    mongo: DocumentStore,
    graph: RepairVoiceGraph,
) -> dict[str, Any]:
    """Reset & seed mock data, run all 10 visits through LangGraph, then promote waitlist."""
    mock_data = load_mock_data(settings)
    visit_date = settings.visit_date or mock_data["visit_date"]
    mock_data = {**mock_data, "visit_date": visit_date}
    db.reset_and_seed(mock_data)
    mongo.reset()

    visit_results: list[dict[str, Any]] = []
    for visit in mock_data["visits"]:
        sim = visit["simulation"]
        res = graph.run_visit(
            visit_id=visit["visit_id"],
            dtmf_sequence=sim["dtmf_sequence"],
            customer_reply=sim.get("customer_reply", ""),
        )
        visit_results.append(
            {
                "visit_id": visit["visit_id"],
                "customer_name": res.get("customer_name"),
                "appliance_type": res.get("appliance_type"),
                "scenario_label": visit.get("scenario_label"),
                "call_outcome": res.get("call_outcome"),
                "final_status": res.get("final_status"),
                "assigned_technician_id": res.get("assigned_technician_id"),
                "assigned_slot_code": res.get("assigned_slot_code"),
                "routed_to_human": res.get("routed_to_human", False),
                "handoff_priority": res.get("handoff_priority"),
                "dnd_opt_out": res.get("dnd_opt_out", False),
                "one_line_reason": res.get("one_line_reason"),
                "session_id": res.get("session_id"),
            }
        )

    waitlist_results = fill_waitlist_slots(db, visit_date)
    schedule_rows = db.get_tomorrow_schedule_by_technician(visit_date)
    human_handoffs = mongo.find_human_handoffs(visit_date)
    dnd_customers = db.get_dnd_customers()

    return {
        "visit_date": visit_date,
        "relational_backend": db.backend_name,
        "document_backend": mongo.backend_name,
        "llm_mode": graph.extractor.llm_mode,
        "visit_results": visit_results,
        "waitlist_results": waitlist_results,
        "schedule_by_technician": schedule_rows,
        "human_handoffs": human_handoffs,
        "dnd_customers": dnd_customers,
    }
