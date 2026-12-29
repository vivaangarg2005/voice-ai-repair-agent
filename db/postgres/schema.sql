-- ============================================================================
-- Voice AI Repair Agent — PostgreSQL Schema (Transactional System of Record)
-- Prevents double-booking at the database level via UNIQUE constraints.
-- ============================================================================

CREATE TABLE IF NOT EXISTS customers (
    customer_id         TEXT PRIMARY KEY,
    full_name           TEXT NOT NULL,
    phone               TEXT NOT NULL UNIQUE,
    preferred_language  TEXT NOT NULL DEFAULT 'en' CHECK (preferred_language IN ('en', 'hi', 'hinglish')),
    address_line        TEXT NOT NULL,
    landmark            TEXT,
    zone                TEXT NOT NULL CHECK (zone IN ('South', 'Central', 'North')),
    dnd_opt_out         BOOLEAN NOT NULL DEFAULT FALSE,
    dnd_opt_out_at      TIMESTAMPTZ,
    dnd_reason          TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS technicians (
    technician_id       TEXT PRIMARY KEY,
    full_name           TEXT NOT NULL,
    phone               TEXT NOT NULL UNIQUE,
    primary_zone        TEXT NOT NULL CHECK (primary_zone IN ('South', 'Central', 'North')),
    skills_json         JSONB NOT NULL, -- e.g. ["AC", "Fridge"]
    active              BOOLEAN NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS time_slots (
    slot_code           TEXT PRIMARY KEY CHECK (slot_code IN ('MORNING_09_12', 'AFTERNOON_12_15', 'EVENING_15_18')),
    display_label       TEXT NOT NULL,
    start_hour          SMALLINT NOT NULL,
    end_hour            SMALLINT NOT NULL,
    CHECK (end_hour > start_hour)
);

INSERT INTO time_slots (slot_code, display_label, start_hour, end_hour) VALUES
    ('MORNING_09_12',   '09:00 - 12:00',  9, 12),
    ('AFTERNOON_12_15', '12:00 - 15:00', 12, 15),
    ('EVENING_15_18',   '15:00 - 18:00', 15, 18)
ON CONFLICT (slot_code) DO NOTHING;

CREATE TABLE IF NOT EXISTS visits (
    visit_id            TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    visit_date          DATE NOT NULL,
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
    needs_human_review  BOOLEAN NOT NULL DEFAULT FALSE,
    priority            TEXT NOT NULL DEFAULT 'NORMAL' CHECK (priority IN ('P0_SAFETY', 'P1_URGENT', 'P2_HIGH', 'NORMAL')),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS waitlist (
    waitlist_id         TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    visit_date          DATE NOT NULL,
    appliance_type      TEXT NOT NULL CHECK (appliance_type IN ('AC', 'Fridge', 'Washing Machine', 'Microwave', 'Geyser', 'RO')),
    reported_issue      TEXT NOT NULL,
    preferred_slot_code TEXT NOT NULL REFERENCES time_slots(slot_code),
    zone                TEXT NOT NULL CHECK (zone IN ('South', 'Central', 'North')),
    priority_rank       INTEGER NOT NULL CHECK (priority_rank > 0),
    allow_alternate_slot BOOLEAN NOT NULL DEFAULT TRUE,
    status              TEXT NOT NULL DEFAULT 'WAITING' CHECK (status IN ('WAITING', 'PROMOTED', 'EXPIRED', 'DND_OPT_OUT')),
    promoted_visit_id   TEXT REFERENCES visits(visit_id),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Safe upgrade migration for pre-existing volumes created before allow_alternate_slot existed
ALTER TABLE waitlist ADD COLUMN IF NOT EXISTS allow_alternate_slot BOOLEAN NOT NULL DEFAULT TRUE;

CREATE TABLE IF NOT EXISTS call_responses (
    response_id         BIGSERIAL PRIMARY KEY,
    session_id          TEXT NOT NULL,
    visit_id            TEXT NOT NULL REFERENCES visits(visit_id),
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    attempt_number      INTEGER NOT NULL CHECK (attempt_number > 0),
    dtmf_digit          TEXT, -- '1', '2', '3', '7', or NULL for no_answer/timeout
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
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS final_schedule (
    schedule_id         BIGSERIAL PRIMARY KEY,
    visit_date          DATE NOT NULL,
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
    assigned_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- HARD GUARANTEE #1: A technician cannot be double-booked for the same date + slot.
    CONSTRAINT uq_technician_date_slot UNIQUE (technician_id, visit_date, slot_code),

    -- HARD GUARANTEE #2: A single visit cannot occupy two slots simultaneously.
    CONSTRAINT uq_schedule_visit UNIQUE (visit_id)
);

-- Indexes for common operational queries
CREATE INDEX IF NOT EXISTS idx_visits_date_status ON visits (visit_date, status);
CREATE INDEX IF NOT EXISTS idx_call_responses_visit ON call_responses (visit_id, attempt_number);
CREATE INDEX IF NOT EXISTS idx_waitlist_lookup ON waitlist (visit_date, status, priority_rank);
CREATE INDEX IF NOT EXISTS idx_customers_dnd ON customers (dnd_opt_out) WHERE dnd_opt_out = TRUE;
CREATE INDEX IF NOT EXISTS idx_final_schedule_date_tech ON final_schedule (visit_date, technician_id, slot_code);
