"""Relational transactional store (PostgreSQL primary, SQLite schema-identical mirror)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Protocol

from src.config import PROJECT_ROOT, Settings

SLOT_ORDER = {"MORNING_09_12": 1, "AFTERNOON_12_15": 2, "EVENING_15_18": 3}

SQLITE_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    customer_id         TEXT PRIMARY KEY,
    full_name           TEXT NOT NULL,
    phone               TEXT NOT NULL UNIQUE,
    preferred_language  TEXT NOT NULL DEFAULT 'en' CHECK (preferred_language IN ('en', 'hi', 'hinglish')),
    address_line        TEXT NOT NULL,
    landmark            TEXT,
    zone                TEXT NOT NULL CHECK (zone IN ('South', 'Central', 'North')),
    dnd_opt_out         INTEGER NOT NULL DEFAULT 0,
    dnd_opt_out_at      TEXT,
    dnd_reason          TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS technicians (
    technician_id       TEXT PRIMARY KEY,
    full_name           TEXT NOT NULL,
    phone               TEXT NOT NULL UNIQUE,
    primary_zone        TEXT NOT NULL CHECK (primary_zone IN ('South', 'Central', 'North')),
    skills_json         TEXT NOT NULL,
    active              INTEGER NOT NULL DEFAULT 1,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS time_slots (
    slot_code           TEXT PRIMARY KEY CHECK (slot_code IN ('MORNING_09_12', 'AFTERNOON_12_15', 'EVENING_15_18')),
    display_label       TEXT NOT NULL,
    start_hour          INTEGER NOT NULL,
    end_hour            INTEGER NOT NULL,
    CHECK (end_hour > start_hour)
);

CREATE TABLE IF NOT EXISTS visits (
    visit_id            TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    visit_date          TEXT NOT NULL,
    appliance_type      TEXT NOT NULL CHECK (appliance_type IN ('AC', 'Fridge', 'Washing Machine', 'Microwave', 'Geyser', 'RO')),
    reported_issue      TEXT,
    requested_slot_code TEXT NOT NULL REFERENCES time_slots(slot_code),
    original_tech_id    TEXT REFERENCES technicians(technician_id),
    status              TEXT NOT NULL DEFAULT 'PENDING_CONFIRMATION' CHECK (
                            status IN (
                                'PENDING_CONFIRMATION',
                                'CONFIRMED',
                                'CANCELLED',
                                'RESCHEDULED',
                                'RESCHEDULE_NEEDED',
                                'NO_ANSWER',
                                'WRONG_KEY',
                                'DND_OPT_OUT',
                                'HUMAN_HANDOFF_URGENT',
                                'HUMAN_HANDOFF_UNCLEAR',
                                'HUMAN_HANDOFF_FAQ',
                                'FILLED_FROM_WAITLIST'
                            )
                        ),
    needs_human_review  INTEGER NOT NULL DEFAULT 0,
    priority            TEXT NOT NULL DEFAULT 'NORMAL' CHECK (priority IN ('P0_SAFETY', 'P1_URGENT', 'P2_HIGH', 'NORMAL')),
    updated_at          TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS waitlist (
    waitlist_id         TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    visit_date          TEXT NOT NULL,
    appliance_type      TEXT NOT NULL CHECK (appliance_type IN ('AC', 'Fridge', 'Washing Machine', 'Microwave', 'Geyser', 'RO')),
    reported_issue      TEXT NOT NULL,
    preferred_slot_code TEXT NOT NULL REFERENCES time_slots(slot_code),
    zone                TEXT NOT NULL CHECK (zone IN ('South', 'Central', 'North')),
    priority_rank       INTEGER NOT NULL CHECK (priority_rank > 0),
    allow_alternate_slot INTEGER NOT NULL DEFAULT 1,
    status              TEXT NOT NULL DEFAULT 'WAITING' CHECK (status IN ('WAITING', 'PROMOTED', 'EXPIRED', 'DND_OPT_OUT')),
    promoted_visit_id   TEXT REFERENCES visits(visit_id),
    updated_at          TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS call_responses (
    response_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL,
    visit_id            TEXT NOT NULL REFERENCES visits(visit_id),
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    attempt_number      INTEGER NOT NULL CHECK (attempt_number > 0),
    dtmf_digit          TEXT,
    response_type       TEXT NOT NULL CHECK (
                            response_type IN (
                                'CONFIRMED',
                                'CANCELLED',
                                'RESCHEDULE',
                                'WRONG_KEY',
                                'NO_ANSWER',
                                'OVERRIDE_CANCEL',
                                'DND_OPT_OUT',
                                'SAFETY_ALERT',
                                'SKIPPED_DND'
                            )
                        ),
    agent_reply         TEXT NOT NULL,
    customer_utterance  TEXT,
    language_detected   TEXT DEFAULT 'en',
    idempotency_key     TEXT NOT NULL UNIQUE,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS final_schedule (
    schedule_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    visit_date          TEXT NOT NULL,
    technician_id       TEXT NOT NULL REFERENCES technicians(technician_id),
    slot_code           TEXT NOT NULL REFERENCES time_slots(slot_code),
    visit_id            TEXT NOT NULL REFERENCES visits(visit_id),
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    source              TEXT NOT NULL CHECK (source IN ('BOOKED_CONFIRMED', 'BOOKED_RESCHEDULED', 'WAITLIST_PROMOTED')),
    waitlist_id         TEXT REFERENCES waitlist(waitlist_id),
    appliance_type      TEXT NOT NULL,
    landmark            TEXT,
    problem_summary     TEXT,
    decision_reason     TEXT NOT NULL,
    assigned_at         TEXT NOT NULL,
    CONSTRAINT uq_technician_date_slot UNIQUE (technician_id, visit_date, slot_code),
    CONSTRAINT uq_schedule_visit UNIQUE (visit_id)
);

CREATE INDEX IF NOT EXISTS idx_visits_date_status ON visits (visit_date, status);
CREATE INDEX IF NOT EXISTS idx_call_responses_visit ON call_responses (visit_id, attempt_number);
CREATE INDEX IF NOT EXISTS idx_waitlist_lookup ON waitlist (visit_date, status, priority_rank);
CREATE INDEX IF NOT EXISTS idx_final_schedule_date_tech ON final_schedule (visit_date, technician_id, slot_code);
"""


class SlotConflictError(Exception):
    """Raised when a technician slot cannot be assigned due to UNIQUE double-booking guard."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RelationalStore(Protocol):
    backend_name: str

    def reset_and_seed(self, mock_data: dict[str, Any]) -> None: ...
    def get_visit_context(self, visit_id: str) -> dict[str, Any]: ...
    def list_visits(self, visit_date: str) -> list[dict[str, Any]]: ...
    def is_customer_dnd(self, customer_id: str) -> bool: ...
    def mark_customer_dnd(self, customer_id: str, reason: str) -> None: ...
    def record_call_response(
        self,
        *,
        session_id: str,
        visit_id: str,
        customer_id: str,
        attempt_number: int,
        dtmf_digit: Optional[str],
        response_type: str,
        agent_reply: str,
        customer_utterance: str = "",
        language_detected: str = "en",
        idempotency_key: str,
    ) -> None: ...
    def update_visit_status(
        self,
        visit_id: str,
        *,
        status: str,
        reported_issue: Optional[str] = None,
        requested_slot_code: Optional[str] = None,
        needs_human_review: bool = False,
        priority: str = "NORMAL",
    ) -> None: ...
    def get_technicians(self) -> list[dict[str, Any]]: ...
    def find_available_technician(
        self,
        visit_date: str,
        appliance_type: str,
        slot_code: str,
        preferred_zone: Optional[str] = None,
        exclude_visit_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]: ...
    def find_alternative_slots(
        self,
        visit_date: str,
        appliance_type: str,
        exclude_slot: Optional[str] = None,
        preferred_zone: Optional[str] = None,
        exclude_visit_id: Optional[str] = None,
    ) -> list[dict[str, str]]: ...
    def assign_schedule_slot(
        self,
        *,
        visit_date: str,
        technician_id: str,
        slot_code: str,
        visit_id: str,
        customer_id: str,
        source: str,
        appliance_type: str,
        landmark: Optional[str],
        problem_summary: Optional[str],
        decision_reason: str,
        waitlist_id: Optional[str] = None,
        replace_existing: bool = False,
    ) -> None: ...
    def release_schedule_slot(self, visit_id: str) -> bool: ...
    def get_waitlist(self, visit_date: str) -> list[dict[str, Any]]: ...
    def promote_waitlist_entry(
        self,
        *,
        waitlist_entry: dict[str, Any],
        technician_id: str,
        slot_code: str,
        visit_date: str,
        decision_reason: str,
    ) -> str: ...
    def get_tomorrow_schedule_by_technician(self, visit_date: str) -> list[dict[str, Any]]: ...
    def get_call_responses(self, visit_id: Optional[str] = None) -> list[dict[str, Any]]: ...
    def get_dnd_customers(self) -> list[dict[str, Any]]: ...
    def get_schedule_demo_sql(self, visit_date: str) -> str: ...
    def close(self) -> None: ...


class SQLiteRelationalStore:
    """Zero-setup local mirror enforcing the exact PostgreSQL schema & UNIQUE constraints."""

    backend_name = "sqlite_local_mirror_of_postgres"

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SQLITE_SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _ensure_current_schema(self) -> None:
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='visits'"
        ).fetchone()
        if not row or "PENDING_CONFIRMATION" not in (row["sql"] or "") or "CHECK" not in (row["sql"] or ""):
            self.conn.executescript(
                """
                PRAGMA foreign_keys = OFF;
                DROP TABLE IF EXISTS final_schedule;
                DROP TABLE IF EXISTS call_responses;
                DROP TABLE IF EXISTS waitlist;
                DROP TABLE IF EXISTS visits;
                DROP TABLE IF EXISTS technicians;
                DROP TABLE IF EXISTS customers;
                DROP TABLE IF EXISTS time_slots;
                PRAGMA foreign_keys = ON;
                """
                + SQLITE_SCHEMA_SQL
            )

    def reset_and_seed(self, mock_data: dict[str, Any]) -> None:
        visit_date = mock_data["visit_date"]
        now = _now_iso()
        with self._lock, self.conn:
            self._ensure_current_schema()
            for tbl in ("final_schedule", "call_responses", "waitlist", "visits", "technicians", "customers", "time_slots"):
                self.conn.execute(f"DELETE FROM {tbl}")
            for slot in mock_data["time_slots"]:
                self.conn.execute(
                    "INSERT INTO time_slots (slot_code, display_label, start_hour, end_hour) VALUES (?, ?, ?, ?)",
                    (slot["slot_code"], slot["display_label"], slot["start_hour"], slot["end_hour"]),
                )
            for tech in mock_data["technicians"]:
                self.conn.execute(
                    "INSERT INTO technicians (technician_id, full_name, phone, primary_zone, skills_json, active, created_at) "
                    "VALUES (?, ?, ?, ?, ?, 1, ?)",
                    (tech["technician_id"], tech["full_name"], tech["phone"], tech["primary_zone"], json.dumps(tech["skills"]), now),
                )
            for cust in mock_data["customers"]:
                self.conn.execute(
                    "INSERT INTO customers (customer_id, full_name, phone, preferred_language, address_line, landmark, zone, dnd_opt_out, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
                    (
                        cust["customer_id"],
                        cust["full_name"],
                        cust["phone"],
                        cust.get("preferred_language", "en"),
                        cust["address_line"],
                        cust.get("landmark"),
                        cust["zone"],
                        now,
                        now,
                    ),
                )
            for visit in mock_data["visits"]:
                self.conn.execute(
                    "INSERT INTO visits (visit_id, customer_id, visit_date, appliance_type, reported_issue, requested_slot_code, original_tech_id, status, needs_human_review, priority, updated_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING_CONFIRMATION', 0, 'NORMAL', ?, ?)",
                    (
                        visit["visit_id"],
                        visit["customer_id"],
                        visit_date,
                        visit["appliance_type"],
                        visit.get("reported_issue"),
                        visit["requested_slot_code"],
                        visit.get("original_tech_id"),
                        now,
                        now,
                    ),
                )
            for wl in mock_data["waitlist"]:
                self.conn.execute(
                    "INSERT INTO waitlist (waitlist_id, customer_id, visit_date, appliance_type, reported_issue, preferred_slot_code, zone, priority_rank, allow_alternate_slot, status, updated_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'WAITING', ?, ?)",
                    (
                        wl["waitlist_id"],
                        wl["customer_id"],
                        visit_date,
                        wl["appliance_type"],
                        wl["reported_issue"],
                        wl["preferred_slot_code"],
                        wl["zone"],
                        wl["priority_rank"],
                        1 if wl.get("allow_alternate_slot", True) else 0,
                        now,
                        now,
                    ),
                )

    def get_visit_context(self, visit_id: str) -> dict[str, Any]:
        with self._lock:
            row = self.conn.execute(
                """
                SELECT v.*, c.full_name AS customer_name, c.phone, c.preferred_language,
                       c.address_line, c.landmark AS customer_landmark, c.zone,
                       c.dnd_opt_out, t.full_name AS original_tech_name
                FROM visits v
                JOIN customers c ON c.customer_id = v.customer_id
                LEFT JOIN technicians t ON t.technician_id = v.original_tech_id
                WHERE v.visit_id = ?
                """,
                (visit_id,),
            ).fetchone()
        if not row:
            raise KeyError(f"Visit {visit_id} not found")
        d = dict(row)
        d["dnd_opt_out"] = bool(d["dnd_opt_out"])
        d["needs_human_review"] = bool(d["needs_human_review"])
        return d

    def list_visits(self, visit_date: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT v.*, c.full_name AS customer_name, c.zone, c.dnd_opt_out
                FROM visits v
                JOIN customers c ON c.customer_id = v.customer_id
                WHERE v.visit_date = ?
                ORDER BY v.visit_id
                """,
                (visit_date,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["dnd_opt_out"] = bool(d["dnd_opt_out"])
            d["needs_human_review"] = bool(d["needs_human_review"])
            out.append(d)
        return out

    def is_customer_dnd(self, customer_id: str) -> bool:
        with self._lock:
            row = self.conn.execute("SELECT dnd_opt_out FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
        return bool(row and row["dnd_opt_out"])

    def mark_customer_dnd(self, customer_id: str, reason: str) -> None:
        now = _now_iso()
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE customers SET dnd_opt_out = 1, dnd_opt_out_at = ?, dnd_reason = ?, updated_at = ? WHERE customer_id = ?",
                (now, reason, now, customer_id),
            )
            self.conn.execute(
                "UPDATE waitlist SET status = 'DND_OPT_OUT', updated_at = ? WHERE customer_id = ? AND status = 'WAITING'",
                (now, customer_id),
            )
            # Release any already-scheduled slots & halt active visits for this customer
            self.conn.execute("DELETE FROM final_schedule WHERE customer_id = ?", (customer_id,))
            self.conn.execute(
                "UPDATE visits SET status = 'DND_OPT_OUT', needs_human_review = 0, priority = 'NORMAL', updated_at = ? "
                "WHERE customer_id = ? AND status NOT IN ('CANCELLED', 'DND_OPT_OUT')",
                (now, customer_id),
            )

    def record_call_response(
        self,
        *,
        session_id: str,
        visit_id: str,
        customer_id: str,
        attempt_number: int,
        dtmf_digit: Optional[str],
        response_type: str,
        agent_reply: str,
        customer_utterance: str = "",
        language_detected: str = "en",
        idempotency_key: str,
    ) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT INTO call_responses (
                    session_id, visit_id, customer_id, attempt_number,
                    dtmf_digit, response_type, agent_reply, customer_utterance,
                    language_detected, idempotency_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (idempotency_key) DO NOTHING
                """,
                (
                    session_id,
                    visit_id,
                    customer_id,
                    attempt_number,
                    dtmf_digit,
                    response_type,
                    agent_reply,
                    customer_utterance,
                    language_detected,
                    idempotency_key,
                    _now_iso(),
                ),
            )

    def update_visit_status(
        self,
        visit_id: str,
        *,
        status: str,
        reported_issue: Optional[str] = None,
        requested_slot_code: Optional[str] = None,
        needs_human_review: bool = False,
        priority: str = "NORMAL",
    ) -> None:
        now = _now_iso()
        fields = ["status = ?", "needs_human_review = ?", "priority = ?", "updated_at = ?"]
        params: list[Any] = [status, 1 if needs_human_review else 0, priority, now]
        if reported_issue:
            fields.append("reported_issue = ?")
            params.append(reported_issue)
        if requested_slot_code:
            fields.append("requested_slot_code = ?")
            params.append(requested_slot_code)
        params.append(visit_id)
        with self._lock, self.conn:
            self.conn.execute(f"UPDATE visits SET {', '.join(fields)} WHERE visit_id = ?", params)

    def get_technicians(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM technicians WHERE active = 1 ORDER BY technician_id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["skills"] = json.loads(d.pop("skills_json"))
            d["active"] = bool(d["active"])
            out.append(d)
        return out

    def _occupied_pairs(self, visit_date: str, exclude_visit_id: Optional[str] = None) -> set[tuple[str, str]]:
        with self._lock:
            if exclude_visit_id:
                rows = self.conn.execute(
                    "SELECT technician_id, slot_code FROM final_schedule WHERE visit_date = ? AND visit_id != ?",
                    (visit_date, exclude_visit_id),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT technician_id, slot_code FROM final_schedule WHERE visit_date = ?",
                    (visit_date,),
                ).fetchall()
        return {(r["technician_id"], r["slot_code"]) for r in rows}

    def find_available_technician(
        self,
        visit_date: str,
        appliance_type: str,
        slot_code: str,
        preferred_zone: Optional[str] = None,
        exclude_visit_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            occupied = self._occupied_pairs(visit_date, exclude_visit_id=exclude_visit_id)
            techs = self.get_technicians()
        candidates = []
        for tech in techs:
            if appliance_type not in tech["skills"]:
                continue
            if (tech["technician_id"], slot_code) in occupied:
                continue
            zone_rank = 0 if (preferred_zone and tech["primary_zone"] == preferred_zone) else 1
            candidates.append((zone_rank, tech["technician_id"], tech))
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates[0][2]

    def find_alternative_slots(
        self,
        visit_date: str,
        appliance_type: str,
        exclude_slot: Optional[str] = None,
        preferred_zone: Optional[str] = None,
        exclude_visit_id: Optional[str] = None,
    ) -> list[dict[str, str]]:
        with self._lock:
            occupied = self._occupied_pairs(visit_date, exclude_visit_id=exclude_visit_id)
            slots = self.conn.execute("SELECT slot_code, display_label FROM time_slots ORDER BY start_hour").fetchall()
            techs = [t for t in self.get_technicians() if appliance_type in t["skills"]]
        techs.sort(key=lambda t: (0 if (preferred_zone and t["primary_zone"] == preferred_zone) else 1, t["technician_id"]))
        alternatives: list[dict[str, str]] = []
        for s in slots:
            sc = s["slot_code"]
            if sc == exclude_slot:
                continue
            for t in techs:
                if (t["technician_id"], sc) not in occupied:
                    alternatives.append(
                        {
                            "slot_code": sc,
                            "display_label": s["display_label"],
                            "technician_id": t["technician_id"],
                            "technician_name": t["full_name"],
                            "zone": t["primary_zone"],
                        }
                    )
                    break
        return alternatives

    def release_schedule_slot(self, visit_id: str) -> bool:
        with self._lock, self.conn:
            cur = self.conn.execute("DELETE FROM final_schedule WHERE visit_id = ?", (visit_id,))
        return cur.rowcount > 0

    def assign_schedule_slot(
        self,
        *,
        visit_date: str,
        technician_id: str,
        slot_code: str,
        visit_id: str,
        customer_id: str,
        source: str,
        appliance_type: str,
        landmark: Optional[str],
        problem_summary: Optional[str],
        decision_reason: str,
        waitlist_id: Optional[str] = None,
        replace_existing: bool = False,
    ) -> None:
        try:
            with self._lock, self.conn:
                if replace_existing:
                    self.conn.execute("DELETE FROM final_schedule WHERE visit_id = ?", (visit_id,))
                self.conn.execute(
                    """
                    INSERT INTO final_schedule (
                        visit_date, technician_id, slot_code, visit_id, customer_id,
                        source, waitlist_id, appliance_type, landmark, problem_summary,
                        decision_reason, assigned_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        visit_date,
                        technician_id,
                        slot_code,
                        visit_id,
                        customer_id,
                        source,
                        waitlist_id,
                        appliance_type,
                        landmark,
                        problem_summary,
                        decision_reason,
                        _now_iso(),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            msg = str(exc)
            if "final_schedule.technician_id" in msg and "final_schedule.slot_code" in msg:
                raise SlotConflictError(
                    f"Double-booking blocked by UNIQUE constraint (technician={technician_id}, date={visit_date}, slot={slot_code}): {exc}"
                ) from exc
            if "final_schedule.visit_id" in msg:
                raise SlotConflictError(
                    f"Visit {visit_id} is already assigned a slot (UNIQUE visit_id): {exc}"
                ) from exc
            raise

    def get_waitlist(self, visit_date: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT w.*, c.full_name AS customer_name, c.phone, c.landmark, c.dnd_opt_out
                FROM waitlist w
                JOIN customers c ON c.customer_id = w.customer_id
                WHERE w.visit_date = ?
                ORDER BY w.priority_rank ASC
                """,
                (visit_date,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["allow_alternate_slot"] = bool(d["allow_alternate_slot"])
            d["dnd_opt_out"] = bool(d["dnd_opt_out"])
            out.append(d)
        return out

    def promote_waitlist_entry(
        self,
        *,
        waitlist_entry: dict[str, Any],
        technician_id: str,
        slot_code: str,
        visit_date: str,
        decision_reason: str,
    ) -> str:
        promoted_visit_id = f"V_WL_{waitlist_entry['waitlist_id']}"
        now = _now_iso()
        try:
            with self._lock, self.conn:
                self.conn.execute(
                    """
                    INSERT INTO visits (
                        visit_id, customer_id, visit_date, appliance_type, reported_issue,
                        requested_slot_code, original_tech_id, status, needs_human_review,
                        priority, updated_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'FILLED_FROM_WAITLIST', 0, 'NORMAL', ?, ?)
                    """,
                    (
                        promoted_visit_id,
                        waitlist_entry["customer_id"],
                        visit_date,
                        waitlist_entry["appliance_type"],
                        waitlist_entry["reported_issue"],
                        slot_code,
                        technician_id,
                        now,
                        now,
                    ),
                )
                self.conn.execute(
                    """
                    INSERT INTO final_schedule (
                        visit_date, technician_id, slot_code, visit_id, customer_id,
                        source, waitlist_id, appliance_type, landmark, problem_summary,
                        decision_reason, assigned_at
                    ) VALUES (?, ?, ?, ?, ?, 'WAITLIST_PROMOTED', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        visit_date,
                        technician_id,
                        slot_code,
                        promoted_visit_id,
                        waitlist_entry["customer_id"],
                        waitlist_entry["waitlist_id"],
                        waitlist_entry["appliance_type"],
                        waitlist_entry.get("landmark"),
                        waitlist_entry["reported_issue"],
                        decision_reason,
                        now,
                    ),
                )
                self.conn.execute(
                    "UPDATE waitlist SET status = 'PROMOTED', promoted_visit_id = ?, updated_at = ? WHERE waitlist_id = ?",
                    (promoted_visit_id, now, waitlist_entry["waitlist_id"]),
                )
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" in str(exc).upper():
                raise SlotConflictError(
                    f"Atomic waitlist promotion failed due to UNIQUE slot guard ({technician_id}, {visit_date}, {slot_code}): {exc}"
                ) from exc
            raise
        return promoted_visit_id

    def get_schedule_demo_sql(self, visit_date: str) -> str:
        safe_date = visit_date.replace("'", "''")
        return f"""SELECT
    t.technician_id,
    t.full_name AS technician_name,
    t.primary_zone,
    ts.slot_code,
    ts.display_label AS time_window,
    fs.visit_id,
    c.full_name AS customer_name,
    fs.appliance_type,
    fs.landmark,
    fs.source,
    fs.decision_reason
FROM final_schedule fs
JOIN technicians t ON t.technician_id = fs.technician_id
JOIN time_slots ts ON ts.slot_code = fs.slot_code
JOIN customers c   ON c.customer_id = fs.customer_id
WHERE fs.visit_date = '{safe_date}'
ORDER BY t.technician_id, ts.start_hour;"""

    def get_tomorrow_schedule_by_technician(self, visit_date: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT
                    t.technician_id,
                    t.full_name AS technician_name,
                    t.primary_zone,
                    ts.slot_code,
                    ts.display_label AS time_window,
                    fs.visit_id,
                    c.full_name AS customer_name,
                    fs.appliance_type,
                    fs.landmark,
                    fs.source,
                    fs.decision_reason
                FROM final_schedule fs
                JOIN technicians t ON t.technician_id = fs.technician_id
                JOIN time_slots ts ON ts.slot_code = fs.slot_code
                JOIN customers c   ON c.customer_id = fs.customer_id
                WHERE fs.visit_date = ?
                ORDER BY t.technician_id, ts.start_hour
                """,
                (visit_date,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_call_responses(self, visit_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            if visit_id:
                rows = self.conn.execute(
                    "SELECT * FROM call_responses WHERE visit_id = ? ORDER BY attempt_number", (visit_id,)
                ).fetchall()
            else:
                rows = self.conn.execute("SELECT * FROM call_responses ORDER BY response_id").fetchall()
        return [dict(r) for r in rows]

    def get_dnd_customers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT customer_id, full_name, phone, dnd_opt_out, dnd_opt_out_at, dnd_reason FROM customers WHERE dnd_opt_out = 1"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["dnd_opt_out"] = bool(d["dnd_opt_out"])
            out.append(d)
        return out


class PostgresRelationalStore:
    """Real PostgreSQL adapter using psycopg v3 (activated when POSTGRES_URL is set)."""

    backend_name = "postgresql_live"

    def __init__(self, postgres_url: str) -> None:
        import psycopg
        from psycopg.rows import dict_row

        self._psycopg = psycopg
        self._lock = threading.RLock()
        self.conn = psycopg.connect(postgres_url, row_factory=dict_row, autocommit=False)
        schema_sql = (PROJECT_ROOT / "db" / "postgres" / "schema.sql").read_text(encoding="utf-8")
        try:
            with self._lock, self.conn.cursor() as cur:
                cur.execute(schema_sql)
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _run_tx(self, fn):
        with self._lock:
            try:
                res = fn()
                self.conn.commit()
                return res
            except Exception:
                self.conn.rollback()
                raise

    def reset_and_seed(self, mock_data: dict[str, Any]) -> None:
        visit_date = mock_data["visit_date"]

        def _op():
            with self.conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE final_schedule, call_responses, waitlist, visits, technicians, customers RESTART IDENTITY CASCADE")
                for slot in mock_data["time_slots"]:
                    cur.execute(
                        "INSERT INTO time_slots (slot_code, display_label, start_hour, end_hour) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                        (slot["slot_code"], slot["display_label"], slot["start_hour"], slot["end_hour"]),
                    )
                for tech in mock_data["technicians"]:
                    cur.execute(
                        "INSERT INTO technicians (technician_id, full_name, phone, primary_zone, skills_json) VALUES (%s,%s,%s,%s,%s::jsonb)",
                        (tech["technician_id"], tech["full_name"], tech["phone"], tech["primary_zone"], json.dumps(tech["skills"])),
                    )
                for cust in mock_data["customers"]:
                    cur.execute(
                        "INSERT INTO customers (customer_id, full_name, phone, preferred_language, address_line, landmark, zone) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                        (cust["customer_id"], cust["full_name"], cust["phone"], cust.get("preferred_language", "en"), cust["address_line"], cust.get("landmark"), cust["zone"]),
                    )
                for visit in mock_data["visits"]:
                    cur.execute(
                        "INSERT INTO visits (visit_id, customer_id, visit_date, appliance_type, reported_issue, requested_slot_code, original_tech_id) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                        (visit["visit_id"], visit["customer_id"], visit_date, visit["appliance_type"], visit.get("reported_issue"), visit["requested_slot_code"], visit.get("original_tech_id")),
                    )
                for wl in mock_data["waitlist"]:
                    cur.execute(
                        "INSERT INTO waitlist (waitlist_id, customer_id, visit_date, appliance_type, reported_issue, preferred_slot_code, zone, priority_rank, allow_alternate_slot) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                        (wl["waitlist_id"], wl["customer_id"], visit_date, wl["appliance_type"], wl["reported_issue"], wl["preferred_slot_code"], wl["zone"], wl["priority_rank"], bool(wl.get("allow_alternate_slot", True))),
                    )

        self._run_tx(_op)

    def get_visit_context(self, visit_id: str) -> dict[str, Any]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT v.*, c.full_name AS customer_name, c.phone, c.preferred_language,
                               c.address_line, c.landmark AS customer_landmark, c.zone,
                               c.dnd_opt_out, t.full_name AS original_tech_name
                        FROM visits v
                        JOIN customers c ON c.customer_id = v.customer_id
                        LEFT JOIN technicians t ON t.technician_id = v.original_tech_id
                        WHERE v.visit_id = %s
                        """,
                        (visit_id,),
                    )
                    row = cur.fetchone()
            except Exception:
                self.conn.rollback()
                raise
        if not row:
            raise KeyError(f"Visit {visit_id} not found")
        row["visit_date"] = str(row["visit_date"])
        return dict(row)

    def list_visits(self, visit_date: str) -> list[dict[str, Any]]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute(
                        "SELECT v.*, c.full_name AS customer_name, c.zone, c.dnd_opt_out FROM visits v JOIN customers c ON c.customer_id = v.customer_id WHERE v.visit_date = %s ORDER BY v.visit_id",
                        (visit_date,),
                    )
                    rows = cur.fetchall()
            except Exception:
                self.conn.rollback()
                raise
        for r in rows:
            r["visit_date"] = str(r["visit_date"])
        return [dict(r) for r in rows]

    def is_customer_dnd(self, customer_id: str) -> bool:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute("SELECT dnd_opt_out FROM customers WHERE customer_id = %s", (customer_id,))
                    row = cur.fetchone()
            except Exception:
                self.conn.rollback()
                raise
        return bool(row and row["dnd_opt_out"])

    def mark_customer_dnd(self, customer_id: str, reason: str) -> None:
        def _op():
            with self.conn.cursor() as cur:
                cur.execute(
                    "UPDATE customers SET dnd_opt_out = TRUE, dnd_opt_out_at = NOW(), dnd_reason = %s, updated_at = NOW() WHERE customer_id = %s",
                    (reason, customer_id),
                )
                cur.execute(
                    "UPDATE waitlist SET status = 'DND_OPT_OUT', updated_at = NOW() WHERE customer_id = %s AND status = 'WAITING'",
                    (customer_id,),
                )
                cur.execute("DELETE FROM final_schedule WHERE customer_id = %s", (customer_id,))
                cur.execute(
                    "UPDATE visits SET status = 'DND_OPT_OUT', needs_human_review = FALSE, priority = 'NORMAL', updated_at = NOW() "
                    "WHERE customer_id = %s AND status NOT IN ('CANCELLED', 'DND_OPT_OUT')",
                    (customer_id,),
                )

        self._run_tx(_op)

    def record_call_response(
        self,
        *,
        session_id: str,
        visit_id: str,
        customer_id: str,
        attempt_number: int,
        dtmf_digit: Optional[str],
        response_type: str,
        agent_reply: str,
        customer_utterance: str = "",
        language_detected: str = "en",
        idempotency_key: str,
    ) -> None:
        def _op():
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO call_responses (
                        session_id, visit_id, customer_id, attempt_number,
                        dtmf_digit, response_type, agent_reply, customer_utterance,
                        language_detected, idempotency_key
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (idempotency_key) DO NOTHING
                    """,
                    (session_id, visit_id, customer_id, attempt_number, dtmf_digit, response_type, agent_reply, customer_utterance, language_detected, idempotency_key),
                )

        self._run_tx(_op)

    def update_visit_status(
        self,
        visit_id: str,
        *,
        status: str,
        reported_issue: Optional[str] = None,
        requested_slot_code: Optional[str] = None,
        needs_human_review: bool = False,
        priority: str = "NORMAL",
    ) -> None:
        sets = ["status = %s", "needs_human_review = %s", "priority = %s", "updated_at = NOW()"]
        params: list[Any] = [status, needs_human_review, priority]
        if reported_issue:
            sets.append("reported_issue = %s")
            params.append(reported_issue)
        if requested_slot_code:
            sets.append("requested_slot_code = %s")
            params.append(requested_slot_code)
        params.append(visit_id)

        def _op():
            with self.conn.cursor() as cur:
                cur.execute(f"UPDATE visits SET {', '.join(sets)} WHERE visit_id = %s", params)

        self._run_tx(_op)

    def get_technicians(self) -> list[dict[str, Any]]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute("SELECT * FROM technicians WHERE active = TRUE ORDER BY technician_id")
                    rows = cur.fetchall()
            except Exception:
                self.conn.rollback()
                raise
        out = []
        for r in rows:
            d = dict(r)
            skills = d.pop("skills_json")
            d["skills"] = skills if isinstance(skills, list) else json.loads(skills)
            out.append(d)
        return out

    def _occupied_pairs(self, visit_date: str, exclude_visit_id: Optional[str] = None) -> set[tuple[str, str]]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    if exclude_visit_id:
                        cur.execute(
                            "SELECT technician_id, slot_code FROM final_schedule WHERE visit_date = %s AND visit_id != %s",
                            (visit_date, exclude_visit_id),
                        )
                    else:
                        cur.execute("SELECT technician_id, slot_code FROM final_schedule WHERE visit_date = %s", (visit_date,))
                    return {(r["technician_id"], r["slot_code"]) for r in cur.fetchall()}
            except Exception:
                self.conn.rollback()
                raise

    def find_available_technician(
        self,
        visit_date: str,
        appliance_type: str,
        slot_code: str,
        preferred_zone: Optional[str] = None,
        exclude_visit_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            occupied = self._occupied_pairs(visit_date, exclude_visit_id=exclude_visit_id)
            techs = self.get_technicians()
        candidates = [
            (0 if (preferred_zone and t["primary_zone"] == preferred_zone) else 1, t["technician_id"], t)
            for t in techs
            if appliance_type in t["skills"] and (t["technician_id"], slot_code) not in occupied
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates[0][2]

    def find_alternative_slots(
        self,
        visit_date: str,
        appliance_type: str,
        exclude_slot: Optional[str] = None,
        preferred_zone: Optional[str] = None,
        exclude_visit_id: Optional[str] = None,
    ) -> list[dict[str, str]]:
        with self._lock:
            try:
                occupied = self._occupied_pairs(visit_date, exclude_visit_id=exclude_visit_id)
                with self.conn.cursor() as cur:
                    cur.execute("SELECT slot_code, display_label FROM time_slots ORDER BY start_hour")
                    slots = cur.fetchall()
                techs = [t for t in self.get_technicians() if appliance_type in t["skills"]]
            except Exception:
                self.conn.rollback()
                raise
        techs.sort(key=lambda t: (0 if (preferred_zone and t["primary_zone"] == preferred_zone) else 1, t["technician_id"]))
        out: list[dict[str, str]] = []
        for s in slots:
            if s["slot_code"] == exclude_slot:
                continue
            for t in techs:
                if (t["technician_id"], s["slot_code"]) not in occupied:
                    out.append({"slot_code": s["slot_code"], "display_label": s["display_label"], "technician_id": t["technician_id"], "technician_name": t["full_name"], "zone": t["primary_zone"]})
                    break
        return out

    def release_schedule_slot(self, visit_id: str) -> bool:
        def _op():
            with self.conn.cursor() as cur:
                cur.execute("DELETE FROM final_schedule WHERE visit_id = %s", (visit_id,))
                return cur.rowcount > 0

        return bool(self._run_tx(_op))

    def assign_schedule_slot(
        self,
        *,
        visit_date: str,
        technician_id: str,
        slot_code: str,
        visit_id: str,
        customer_id: str,
        source: str,
        appliance_type: str,
        landmark: Optional[str],
        problem_summary: Optional[str],
        decision_reason: str,
        waitlist_id: Optional[str] = None,
        replace_existing: bool = False,
    ) -> None:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    if replace_existing:
                        cur.execute("DELETE FROM final_schedule WHERE visit_id = %s", (visit_id,))
                    cur.execute(
                        """
                        INSERT INTO final_schedule (
                            visit_date, technician_id, slot_code, visit_id, customer_id,
                            source, waitlist_id, appliance_type, landmark, problem_summary, decision_reason
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        """,
                        (visit_date, technician_id, slot_code, visit_id, customer_id, source, waitlist_id, appliance_type, landmark, problem_summary, decision_reason),
                    )
                self.conn.commit()
            except self._psycopg.errors.UniqueViolation as exc:
                self.conn.rollback()
                if "uq_schedule_visit" in str(exc):
                    raise SlotConflictError(f"Visit {visit_id} is already assigned a slot (uq_schedule_visit): {exc}") from exc
                raise SlotConflictError(
                    f"Double-booking blocked by PostgreSQL UNIQUE constraint ({technician_id}, {visit_date}, {slot_code}): {exc}"
                ) from exc
            except Exception:
                self.conn.rollback()
                raise

    def get_waitlist(self, visit_date: str) -> list[dict[str, Any]]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT w.*, c.full_name AS customer_name, c.phone, c.landmark, c.dnd_opt_out
                        FROM waitlist w JOIN customers c ON c.customer_id = w.customer_id
                        WHERE w.visit_date = %s ORDER BY w.priority_rank ASC
                        """,
                        (visit_date,),
                    )
                    rows = cur.fetchall()
            except Exception:
                self.conn.rollback()
                raise
        for r in rows:
            r["allow_alternate_slot"] = bool(r.get("allow_alternate_slot", True))
            r["dnd_opt_out"] = bool(r["dnd_opt_out"])
            r["visit_date"] = str(r["visit_date"])
        return [dict(r) for r in rows]

    def promote_waitlist_entry(self, *, waitlist_entry: dict[str, Any], technician_id: str, slot_code: str, visit_date: str, decision_reason: str) -> str:
        promoted_visit_id = f"V_WL_{waitlist_entry['waitlist_id']}"
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO visits (visit_id, customer_id, visit_date, appliance_type, reported_issue, requested_slot_code, original_tech_id, status)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,'FILLED_FROM_WAITLIST')
                        """,
                        (promoted_visit_id, waitlist_entry["customer_id"], visit_date, waitlist_entry["appliance_type"], waitlist_entry["reported_issue"], slot_code, technician_id),
                    )
                    cur.execute(
                        """
                        INSERT INTO final_schedule (
                            visit_date, technician_id, slot_code, visit_id, customer_id,
                            source, waitlist_id, appliance_type, landmark, problem_summary, decision_reason
                        ) VALUES (%s,%s,%s,%s,%s,'WAITLIST_PROMOTED',%s,%s,%s,%s,%s)
                        """,
                        (visit_date, technician_id, slot_code, promoted_visit_id, waitlist_entry["customer_id"], waitlist_entry["waitlist_id"], waitlist_entry["appliance_type"], waitlist_entry.get("landmark"), waitlist_entry["reported_issue"], decision_reason),
                    )
                    cur.execute("UPDATE waitlist SET status = 'PROMOTED', promoted_visit_id = %s, updated_at = NOW() WHERE waitlist_id = %s", (promoted_visit_id, waitlist_entry["waitlist_id"]))
                self.conn.commit()
            except self._psycopg.errors.UniqueViolation as exc:
                self.conn.rollback()
                raise SlotConflictError(f"Waitlist promotion blocked by UNIQUE constraint: {exc}") from exc
            except Exception:
                self.conn.rollback()
                raise
        return promoted_visit_id

    def get_schedule_demo_sql(self, visit_date: str) -> str:
        safe_date = visit_date.replace("'", "''")
        return f"""SELECT
    t.technician_id,
    t.full_name AS technician_name,
    t.primary_zone,
    ts.slot_code,
    ts.display_label AS time_window,
    fs.visit_id,
    c.full_name AS customer_name,
    fs.appliance_type,
    fs.landmark,
    fs.source,
    fs.decision_reason
FROM final_schedule fs
JOIN technicians t ON t.technician_id = fs.technician_id
JOIN time_slots ts ON ts.slot_code = fs.slot_code
JOIN customers c   ON c.customer_id = fs.customer_id
WHERE fs.visit_date = DATE '{safe_date}'
ORDER BY t.technician_id, ts.start_hour;"""

    def get_tomorrow_schedule_by_technician(self, visit_date: str) -> list[dict[str, Any]]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT
                            t.technician_id,
                            t.full_name AS technician_name,
                            t.primary_zone,
                            ts.slot_code,
                            ts.display_label AS time_window,
                            fs.visit_id,
                            c.full_name AS customer_name,
                            fs.appliance_type,
                            fs.landmark,
                            fs.source,
                            fs.decision_reason
                        FROM final_schedule fs
                        JOIN technicians t ON t.technician_id = fs.technician_id
                        JOIN time_slots ts ON ts.slot_code = fs.slot_code
                        JOIN customers c   ON c.customer_id = fs.customer_id
                        WHERE fs.visit_date = %s
                        ORDER BY t.technician_id, ts.start_hour
                        """,
                        (visit_date,),
                    )
                    return [dict(r) for r in cur.fetchall()]
            except Exception:
                self.conn.rollback()
                raise

    def get_call_responses(self, visit_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    if visit_id:
                        cur.execute("SELECT * FROM call_responses WHERE visit_id = %s ORDER BY attempt_number", (visit_id,))
                    else:
                        cur.execute("SELECT * FROM call_responses ORDER BY response_id")
                    rows = [dict(r) for r in cur.fetchall()]
            except Exception:
                self.conn.rollback()
                raise
        for r in rows:
            if r.get("created_at") is not None:
                r["created_at"] = str(r["created_at"])
        return rows

    def get_dnd_customers(self) -> list[dict[str, Any]]:
        with self._lock:
            try:
                with self.conn.cursor() as cur:
                    cur.execute("SELECT customer_id, full_name, phone, dnd_opt_out, dnd_opt_out_at, dnd_reason FROM customers WHERE dnd_opt_out = TRUE")
                    rows = [dict(r) for r in cur.fetchall()]
            except Exception:
                self.conn.rollback()
                raise
        for r in rows:
            if r.get("dnd_opt_out_at") is not None:
                r["dnd_opt_out_at"] = str(r["dnd_opt_out_at"])
        return rows


def create_relational_store(settings: Settings, db_path: Optional[Path] = None) -> RelationalStore:
    if settings.postgres_url:
        return PostgresRelationalStore(settings.postgres_url)
    return SQLiteRelationalStore(db_path or settings.sqlite_path)
