// ============================================================================
// Voice AI Repair Agent — MongoDB Initialization (Document Store)
// Stores variable-schema transcripts, extracted JSON payloads & agent traces.
// ============================================================================

const targetDb = db.getSiblingDB("repair_agent");

targetDb.createCollection("call_sessions", {
  validator: {
    $jsonSchema: {
      bsonType: "object",
      required: ["session_id", "visit_id", "customer_id", "visit_date", "transcript", "agent_logs", "routed_to_human", "created_at"],
      properties: {
        session_id: { bsonType: "string" },
        visit_id: { bsonType: "string" },
        customer_id: { bsonType: "string" },
        visit_date: { bsonType: "string" },
        language_detected: { bsonType: ["string", "null"] },
        transcript: { bsonType: "array" },
        extracted_json: { bsonType: ["object", "null"] },
        rag_interactions: { bsonType: "array" },
        agent_logs: { bsonType: "array" },
        decision_summary: { bsonType: ["object", "null"] },
        routed_to_human: { bsonType: "bool" },
        handoff_priority: { bsonType: ["string", "null"] },
        handoff_reason: { bsonType: ["string", "null"] },
        dnd_opt_out: { bsonType: "bool" },
        llm_mode: { bsonType: "string" },
        created_at: { bsonType: "string" }
      }
    }
  }
});

targetDb.call_sessions.createIndex({ session_id: 1 }, { unique: true });
targetDb.call_sessions.createIndex({ routed_to_human: 1, handoff_priority: 1, created_at: -1 });
targetDb.call_sessions.createIndex({ visit_id: 1, visit_date: 1 });
targetDb.call_sessions.createIndex({ "extracted_json.is_urgent": 1 });
