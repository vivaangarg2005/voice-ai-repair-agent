-- ============================================================================
-- Voice AI Repair Agent — PostgreSQL Demo & Verification Queries
-- ============================================================================

-- 1. DEMO QUERY: Tomorrow's final schedule grouped/ordered by technician and slot
SELECT
    t.technician_id,
    t.full_name          AS technician_name,
    t.primary_zone,
    ts.slot_code,
    ts.display_label     AS time_window,
    fs.visit_id,
    c.full_name          AS customer_name,
    c.phone,
    fs.appliance_type,
    fs.landmark,
    fs.problem_summary,
    fs.source,
    fs.decision_reason
FROM final_schedule fs
JOIN technicians t  ON t.technician_id = fs.technician_id
JOIN time_slots ts  ON ts.slot_code    = fs.slot_code
JOIN customers c    ON c.customer_id   = fs.customer_id
WHERE fs.visit_date = DATE '2026-12-29'
ORDER BY t.technician_id, ts.start_hour;

-- 2. Double-booking prevention check (uses existing unscheduled visit 'V005' to satisfy FK;
--    EXPECTED: ERROR duplicate key value violates unique constraint "uq_technician_date_slot")
INSERT INTO final_schedule (
    visit_date, technician_id, slot_code, visit_id, customer_id,
    source, appliance_type, decision_reason
) VALUES (
    DATE '2026-12-29', 'T1', 'MORNING_09_12', 'V005', 'C005',
    'BOOKED_CONFIRMED', 'Microwave', 'Intentional conflict test — must be rejected by DB.'
);

-- 3. Audit: Waitlist promotions and freed-slot fills
SELECT
    w.waitlist_id,
    c.full_name AS customer_name,
    w.appliance_type,
    w.preferred_slot_code,
    w.zone,
    w.priority_rank,
    w.status,
    fs.technician_id,
    fs.slot_code AS assigned_slot,
    fs.decision_reason
FROM waitlist w
JOIN customers c ON c.customer_id = w.customer_id
LEFT JOIN final_schedule fs ON fs.waitlist_id = w.waitlist_id
WHERE w.visit_date = DATE '2026-12-29'
ORDER BY w.priority_rank;

-- 4. Compliance audit: Customers marked Do-Not-Call (DND)
SELECT customer_id, full_name, phone, dnd_opt_out, dnd_opt_out_at, dnd_reason
FROM customers
WHERE dnd_opt_out = TRUE;

-- 5. Summary of call responses by outcome
SELECT response_type, COUNT(*) AS attempts
FROM call_responses
GROUP BY response_type
ORDER BY attempts DESC;
