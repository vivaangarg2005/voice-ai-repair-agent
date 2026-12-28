// ============================================================================
// Voice AI Repair Agent — MongoDB Demo & Verification Queries
// ============================================================================

// 1. DEMO QUERY: Find all cases escalated / sent to a human agent (highest urgency first)
db.call_sessions.find(
  { routed_to_human: true },
  {
    _id: 0,
    session_id: 1,
    visit_id: 1,
    customer_id: 1,
    handoff_priority: 1,
    handoff_reason: 1,
    "decision_summary.final_status": 1,
    "extracted_json.appliance_problem": 1,
    "extracted_json.preferred_time_slot": 1,
    created_at: 1
  }
).sort({ handoff_priority: 1, created_at: -1 });

// 2. Inspect one full saved document (transcript + extracted JSON + RAG + agent logs)
db.call_sessions.findOne({ visit_id: "V001" });

// 3. Safety audit: Find all urgent / hazard escalations (e.g., burning smell, sparks)
db.call_sessions.find(
  { "extracted_json.is_urgent": true },
  { visit_id: 1, handoff_priority: 1, handoff_reason: 1, transcript: 1 }
);

// 4. Compliance check: Find sessions where customer opted out (DND)
db.call_sessions.find(
  { dnd_opt_out: true },
  { session_id: 1, visit_id: 1, customer_id: 1, "decision_summary.one_line_reason": 1 }
);
