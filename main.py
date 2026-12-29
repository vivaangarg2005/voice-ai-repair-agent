"""CLI entrypoint for Voice AI Repair Agent."""

from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.campaign import run_daily_campaign
from src.config import get_settings
from src.db.document import create_document_store
from src.db.relational import SlotConflictError, create_relational_store
from src.graph.workflow import create_repair_graph

console = Console()


def cmd_demo() -> None:
    settings = get_settings()
    db = create_relational_store(settings)
    mongo = create_document_store(settings)
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)

    console.print(
        Panel.fit(
            f"[bold cyan]HomeCare Appliances — Voice AI Repair Agent[/bold cyan]\n"
            f"Date: [bold]{settings.visit_date}[/bold] | "
            f"Relational DB: [green]{db.backend_name}[/green] | "
            f"Document DB: [green]{mongo.backend_name}[/green] | "
            f"LLM: [yellow]{graph.extractor.llm_mode}[/yellow]",
            title="Live Campaign Simulation",
        )
    )

    try:
        result = run_daily_campaign(settings=settings, db=db, mongo=mongo, graph=graph)

        # 1. All 10 Visits Outcome Table
        t1 = Table(title="1. Calling + Detail + Decision Outcomes (10 Booked Visits)", show_lines=True)
        for col in ("Visit", "Customer", "Appliance", "Call", "Final Status", "Tech/Slot", "Human?", "One-Line Reason"):
            t1.add_column(col)
        for v in result["visit_results"]:
            ts = f"{v['assigned_technician_id']} / {v['assigned_slot_code']}" if v["assigned_technician_id"] else "-"
            hum = f"[red]YES ({v['handoff_priority']})[/red]" if v["routed_to_human"] else "[green]No[/green]"
            t1.add_row(
                str(v.get("visit_id") or "-"),
                str(v.get("customer_name") or "-"),
                str(v.get("appliance_type") or "-"),
                str(v.get("call_outcome") or "-"),
                str(v.get("final_status") or "-"),
                ts,
                hum,
                str(v.get("one_line_reason") or "-"),
            )
        console.print(t1)

        # 2. Waitlist Promotion Table
        t2 = Table(title="2. Waitlist Processing (4 Customers)", show_lines=True)
        for col in ("WL ID", "Customer", "Appliance", "Status", "Assigned", "One-Line Reason"):
            t2.add_column(col)
        for w in result["waitlist_results"]:
            assigned = f"{w.get('technician_id')} / {w.get('assigned_slot')}" if w.get("technician_id") else "-"
            t2.add_row(w["waitlist_id"], w["customer_name"], w.get("appliance_type", "-"), w["status"], assigned, w["one_line_reason"])
        console.print(t2)

        # 3. Demo SQL Query: Tomorrow's Schedule by Technician
        console.print("\n[bold cyan]3. Demo SQL Query (PostgreSQL Schema) — Tomorrow's Schedule by Technician[/bold cyan]")
        console.print(f"[dim]{db.get_schedule_demo_sql(settings.visit_date)}[/dim]")
        t3 = Table(show_lines=False)
        for col in ("Tech", "Name", "Slot", "Window", "Visit ID", "Customer", "Appliance", "Source"):
            t3.add_column(col)
        for row in result["schedule_by_technician"]:
            t3.add_row(row["technician_id"], row["technician_name"], row["slot_code"], row["time_window"], row["visit_id"], row["customer_name"], row["appliance_type"], row["source"])
        console.print(t3)

        # 4. Double-booking constraint proof (uses an occupied slot + existing unscheduled visit so FK passes too)
        console.print("\n[bold cyan]4. Double-Booking Prevention Test (UNIQUE Constraint)[/bold cyan]")
        scheduled_ids = {r["visit_id"] for r in result["schedule_by_technician"]}
        unscheduled = next(
            (v for v in db.list_visits(settings.visit_date) if v["visit_id"] not in scheduled_ids),
            None,
        )
        target_row = result["schedule_by_technician"][0] if result["schedule_by_technician"] else None
        if target_row and unscheduled:
            try:
                db.assign_schedule_slot(
                    visit_date=settings.visit_date,
                    technician_id=target_row["technician_id"],
                    slot_code=target_row["slot_code"],
                    visit_id=unscheduled["visit_id"],
                    customer_id=unscheduled["customer_id"],
                    source="BOOKED_CONFIRMED",
                    appliance_type=unscheduled["appliance_type"],
                    landmark="Duplicate test",
                    problem_summary="Attempt double-book",
                    decision_reason="Should fail",
                )
                console.print("[red]ERROR: Double-booking was unexpectedly allowed![/red]")
            except SlotConflictError as exc:
                console.print(f"[green]BLOCKED SUCCESSFULLY:[/green] {exc}")
        else:
            console.print("[yellow]Skipped double-booking test (no occupied slot + unscheduled visit pair available).[/yellow]")

        # 5. MongoDB Demo Query: Cases Sent to a Human
        console.print("\n[bold cyan]5. Demo MongoDB Query — Cases Sent to a Human[/bold cyan]")
        console.print(f"[dim]{mongo.get_human_handoff_mongo_query()}[/dim]")
        t4 = Table(show_lines=True)
        for col in ("Visit", "Priority", "Final Status", "Handoff Reason"):
            t4.add_column(col)
        for doc in result["human_handoffs"]:
            t4.add_row(doc["visit_id"], str(doc.get("handoff_priority")), str(doc["decision_summary"]["final_status"]), str(doc.get("handoff_reason")))
        console.print(t4)

        # Save campaign snapshot
        settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        (settings.outputs_dir / "campaign_summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        console.print(f"\n[bold green]Saved full campaign snapshot to {settings.outputs_dir / 'campaign_summary.json'}[/bold green]")
    finally:
        db.close()
        mongo.close()


def cmd_interactive() -> None:
    settings = get_settings()
    db = create_relational_store(settings)
    mongo = create_document_store(settings)
    graph = create_repair_graph(settings=settings, relational_store=db, document_store=mongo)
    console.print("[bold cyan]Interactive Voice AI Simulator (type 'exit' to quit)[/bold cyan]")
    try:
        while True:
            visit_id = console.input("\nVisit ID [V001-V010, default V001]: ").strip() or "V001"
            if visit_id.lower() == "exit":
                break
            dtmf = console.input("DTMF sequence (comma-separated, e.g. 1 or 7,7 or no_answer) [1]: ").strip() or "1"
            reply = console.input("Customer reply (Hindi / Hinglish / English): ").strip()
            try:
                out = graph.run_visit(
                    visit_id=visit_id,
                    dtmf_sequence=[x.strip() for x in dtmf.split(",")],
                    customer_reply=reply,
                )
            except KeyError as exc:
                console.print(f"[red]Invalid visit ID:[/red] {exc}")
                continue
            console.print(Panel(
                f"[bold]Status:[/bold] {out.get('final_status')}\n"
                f"[bold]Agent Reply:[/bold] {out.get('final_customer_message')}\n"
                f"[bold]One-line Reason:[/bold] {out.get('one_line_reason')}\n"
                f"[bold]Extracted JSON:[/bold] {json.dumps(out.get('extracted_json'), ensure_ascii=False)}",
                title=f"Session {out.get('session_id')}",
            ))
    except (EOFError, KeyboardInterrupt):
        console.print("\n[dim]Exiting simulator.[/dim]")
    finally:
        db.close()
        mongo.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice AI Repair Agent CLI")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("demo", help="Run the full 10-visit + 4-waitlist campaign demo")
    sub.add_parser("test-cases", help="Run all 8 core scenario test cases")
    sub.add_parser("traces", help="Generate 1 successful + 1 failed LangSmith trace")
    sub.add_parser("interactive", help="Interactively simulate a customer call")
    sub.add_parser("serve", help="Start the FastAPI web demo dashboard on :8000")
    args = parser.parse_args()

    cmd = args.command or "demo"
    if cmd == "demo":
        cmd_demo()
    elif cmd == "test-cases":
        from scripts.run_test_cases import run_all_test_cases

        report = run_all_test_cases()
        console.print(f"[bold green]Test Cases: {report['passed']}/{report['total']} PASSED[/bold green]")
        sys.exit(0 if report["failed"] == 0 else 1)
    elif cmd == "traces":
        from scripts.run_langsmith_traces import run_traces

        res = run_traces()
        console.print(json.dumps(res, indent=2))
    elif cmd == "interactive":
        cmd_interactive()
    elif cmd == "serve":
        import os
        import uvicorn

        host = os.getenv("HOST", "127.0.0.1")
        port = int(os.getenv("PORT", "8000"))
        uvicorn.run("app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
