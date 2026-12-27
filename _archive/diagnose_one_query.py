"""Fake-only diagnostic harness. Live execution is deliberately unavailable."""
import json

MAX_RESULT_BYTES = 256 * 1024


def serialize_metadata(result):
    """Canonical wire format whose complete UTF-8 size is budgeted."""
    return json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _bounded_snapshot(result, max_bytes):
    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_RESULT_BYTES:
        raise ValueError("invalid_metadata_budget")
    # JSON round-trip detaches all nested containers; input is collector-projected data.
    snapshot = json.loads(serialize_metadata(result))
    while len(serialize_metadata(snapshot).encode("utf-8")) > max_bytes:
        if not snapshot.get("events"):
            raise ValueError("metadata_envelope_exceeds_budget")
        snapshot["events"].pop()
        snapshot["event_count"] = len(snapshot["events"])
        snapshot["incomplete"] = True
        snapshot["reasons"] = sorted(set(snapshot["reasons"]) | {"result_payload_limit"})
    return snapshot

_SAFE_REASONS = frozenset({
    "owner_mismatch", "collector_reused", "max_events", "max_bytes", "unknown_stage",
    "max_depth", "payload_budget", "invalid_enum", "invalid_object", "max_fields",
    "invalid_list", "max_items", "invalid_pair", "invalid_number", "invalid_boolean",
    "invalid_id", "max_string", "invalid_schema", "collector_error",
})


def run_fake_request(engine, question, *, mode="fake", max_result_bytes=MAX_RESULT_BYTES):
    """Caller supplies trusted test fakes; this is not a sandbox for arbitrary engines.

    No engine loader exists here. Returned metadata contains no business output.
    """
    if mode != "fake":
        return _bounded_snapshot({"status": "blocked", "reason": "live_not_authorized"}, max_result_bytes)
    # Reject impossible envelopes before invoking even the supplied fake engine.
    _bounded_snapshot({"status": "failed", "event_count": 0, "events": [],
                       "incomplete": True, "reasons": sorted(_SAFE_REASONS | {
                           "unknown_reason", "request_failed", "no_events", "result_payload_limit"}),
                       "diagnosis_status": "not_evaluated"}, max_result_bytes)
    from query_trace import MemoryTrace, trace_request
    collector = MemoryTrace("fake-request")
    completed = False
    try:
        with trace_request(collector):
            retrieval = engine.retrieve(question)
            engine.answer(question, ret=retrieval)
        completed = True
    except Exception:
        # Never expose exception text, question, result, or traceback.
        pass
    reasons = {reason if type(reason) is str and reason in _SAFE_REASONS else "unknown_reason"
               for reason in collector.reasons}
    count = len(collector.events)
    incomplete = collector.incomplete or not completed or count == 0
    if not completed:
        reasons.add("request_failed")
    if count == 0:
        reasons.add("no_events")
    return _bounded_snapshot({"status": "completed" if completed else "failed", "event_count": count,
            "events": collector.events,
            "incomplete": incomplete, "reasons": sorted(reasons),
            "diagnosis_status": "not_evaluated"}, max_result_bytes)


def main():
    # No dependency loading or live path, even when explicitly executed.
    print("Live mode locked; only injected test fakes are supported.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
