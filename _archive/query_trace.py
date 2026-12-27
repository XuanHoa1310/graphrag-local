"""Bounded, opt-in, memory-only request diagnostics. No document text capture."""
from contextlib import contextmanager
from contextvars import ContextVar
import asyncio
import hashlib
import hmac
import json
import math
import secrets
import threading

_ACTIVE = ContextVar("query_trace", default=None)
N = "number"
I = "opaque_id"
B = "boolean"
# Schemas describe input fields; unknown fields are never traversed or retained.
EDGE = {k: I for k in ("subject", "object", "edge_key", "chunk_id", "traversal_from", "traversal_to")}
EDGE["pages"] = [N]
FACT = dict(EDGE, hop=N, score=N, path=[I], path_edges=[EDGE])
PASSAGE = {"chunk_id": I, "n": N, "pages": [N], "score": N}
CLAIM = {"chunk_id": I, "passage": N, "match": N, "verdict": I, "reason": I}
CLAIM["verdict"] = {"enum": ("SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_INFO")}
REASONS = ("hop_limit", "hub_degree", "visited", "edge_dedup", "no_seeds", "no_edges",
           "retrieval_gate", "no_verified_claims", "non_object", "empty_or_duplicate",
           "quote_missing", "facts_mismatch", "judge_rejected", "semantic_fallback",
           "unsupported_response", "repeat_or_aborted", "other")
META = {k: N for k in ("prompt_eval_count", "eval_count", "total_duration", "load_duration", "prompt_eval_duration", "eval_duration")}
META.update(done=B, done_reason=I)
SCHEMAS = {
    "routing": {"route": I, "global_hints": [I], "hybrid_hints": [I]},
    "generation.attempt": {"attempt": N, "model": I, "options": {k: N for k in ("temperature", "num_predict", "num_ctx", "repeat_penalty", "repeat_last_n")}},
    "generation.result": {"attempt": N, "metadata": META},
    "generation.error": {"attempt": N, "category": I},
    "generation.metadata_unavailable": {"reason": I},
    "retrieval.seeds": {"seeds": [I], "method": I},
    "retrieval.lexical": {"seeds": [I]},
    "bfs.pruned": {"node": I, "hop": N, "reason": I, "edge": EDGE},
    "bfs.empty": {"reason": I},
    "bfs.candidates": {"count": N, "limit": N, "paths": [{"nodes": [I], "edges": [EDGE]}]},
    "bfs.selected": {"facts": [FACT]},
    "retrieval.fusion": {"route": I, "dense": [I], "bm25": [I], "graph": [I], "community": [I], "pool": [I], "k_cand": N, "k_final": N},
    "retrieval.ranked": {"ranked": [[I, N]], "top": [[I, N]], "reranker_present": B},
    "retrieval.filtered": {"passages": [PASSAGE], "abstain": B, "relevance": N, "threshold": N},
    "retrieval.reports": {"report_ids": [I], "community_ids": [I], "chunk_ids": [I]},
    "retrieval.global_entry": {"route": I},
    "retrieval.global_points": {},
    "retrieval.global_reduced": {"passages": [PASSAGE]},
    "context": {"sources": [PASSAGE]},
    "answer.parsed": {"item_count": N},
    "answer.skipped": {"reason": I, "item_index": N},
    "answer.verification": {"kept": [CLAIM], "dropped": [CLAIM]},
    "answer.abstain": {"reason": I},
    "answer.claim": {"item_index": N, "claim": CLAIM, "source_ids": [I],
                     "reason": {"enum": REASONS}, "kept": B},
    "cli.entry": {},
    "cli.final": {"claims": [CLAIM], "dropped": [CLAIM]},
    "dashboard.before_sort": {"passages": [PASSAGE]},
    "dashboard.after_sort": {"passages": [PASSAGE]},
    "dashboard.final": {"claims": [CLAIM], "dropped": [CLAIM], "passages": [PASSAGE]},
}
for _schema in SCHEMAS.values():
    for _key in ("reason", "method", "category"):
        if _key in _schema:
            _schema[_key] = {"enum": REASONS}
SCHEMAS["routing"]["route"] = {"enum": ("local", "global", "hybrid")}
SCHEMAS["bfs.candidate"] = {
    "discovery": N, "rank": N, "score": N, "source_id": I, "edge": EDGE,
    "decision": {"enum": ("candidate_cap", "fact_rank", "selected")}}
SCHEMAS["generation.parse"] = {
    "status": {"enum": ("complete", "valid_empty", "salvage", "failed")}, "count": N}
SCHEMAS["aspect.assessment"] = {
    "aspect": {"enum": ("A1", "A2", "A3")},
    "axis": {"enum": ("context_evidence", "generation_coverage", "grounding")},
    "status": {"enum": ("covered", "missing_evidence", "not_covered", "unknown")},
    "reason": {"enum": ("rubric_fixture", "not_evaluated", "incomplete", "missing_source", "conflict")},
    "source_ids": [I]}


def assess_fixture(rubric=None):
    """Explicit post-response fixture adapter, never invoked by the application."""
    if not enabled():
        return
    collector = _ACTIVE.get()
    for aspect in ("A1", "A2", "A3"):
        for axis in ("context_evidence", "generation_coverage", "grounding"):
            status, reason, sources = "unknown", "not_evaluated", []
            if collector.incomplete:
                reason = "incomplete"
            elif type(rubric) is dict:
                entry = rubric.get((aspect, axis))
                if type(entry) is dict:
                    proposed = entry.get("status")
                    if proposed in ("covered", "missing_evidence", "not_covered", "unknown"):
                        status, reason = proposed, "rubric_fixture"
                    supplied = entry.get("source_ids")
                    if type(supplied) is list and len(supplied) <= collector.max_items:
                        sources = supplied
                    if entry.get("conflict") is True:
                        status, reason = "unknown", "conflict"
                    elif status == "covered" and axis != "generation_coverage" and not sources:
                        status, reason = "unknown", "missing_source"
            emit("aspect.assessment", aspect=aspect, axis=axis, status=status,
                 reason=reason, source_ids=sources)


def _owner():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return threading.get_ident(), id(task) if task is not None else None


class LimitError(Exception):
    pass


class MemoryTrace:
    def __init__(self, request_id, max_events=256, max_bytes=262144,
                 max_fields=32, max_depth=10, max_string=256, max_items=128):
        self.request_id = request_id
        self.max_events, self.max_bytes = max_events, max_bytes
        self.max_fields, self.max_depth = max_fields, max_depth
        self.max_string, self.max_items = max_string, max_items
        self.events = []
        self.incomplete = False
        self.reasons = set()
        self.bytes_used = 0
        self._salt = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._used = False
        self._owner = None

    def fail(self, reason):
        self.incomplete = True
        self.reasons.add(reason)

    def _project(self, value, schema, depth=0, preflight=False):
        if depth > self.max_depth:
            raise LimitError("max_depth")
        if value is None:
            return None
        self._work += 1
        self._cost += 96
        if self._work > self.max_fields * self.max_items or self._cost > self.max_bytes - self.bytes_used:
            raise LimitError("payload_budget")
        if isinstance(schema, dict) and "enum" in schema:
            if type(value) is not str or value not in schema["enum"]:
                raise LimitError("invalid_enum")
            return None if preflight else value
        if isinstance(schema, dict):
            if type(value) is not dict:
                raise LimitError("invalid_object")
            if len(value) > self.max_fields:
                raise LimitError("max_fields")
            if preflight:
                for k, spec in schema.items():
                    if k in value:
                        self._project(value[k], spec, depth + 1, True)
                return None
            return {k: self._project(value[k], spec, depth + 1)
                    for k, spec in schema.items() if k in value}
        if isinstance(schema, list):
            if type(value) not in (list, tuple):
                raise LimitError("invalid_list")
            if len(value) > self.max_items:
                raise LimitError("max_items")
            if preflight:
                if len(schema) > 1 and len(value) != len(schema):
                    raise LimitError("invalid_pair")
                for i, v in enumerate(value):
                    self._project(v, schema[i] if len(schema) > 1 else schema[0], depth + 1, True)
                return None
            if len(schema) > 1:
                if len(value) != len(schema):
                    raise LimitError("invalid_pair")
                return [self._project(v, s, depth + 1) for v, s in zip(value, schema)]
            return [self._project(v, schema[0], depth + 1) for v in value]
        if schema == N:
            if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e18:
                raise LimitError("invalid_number")
            return value
        if schema == B:
            if type(value) is not bool:
                raise LimitError("invalid_boolean")
            return value
        if schema == I:
            if type(value) not in (str, int):
                raise LimitError("invalid_id")
            if type(value) is int and abs(value) > 1e18:
                raise LimitError("invalid_id")
            value = str(value)
            if len(value) > self.max_string:
                raise LimitError("max_string")
            self._cost += len(value) * 4
            if self._cost > self.max_bytes - self.bytes_used:
                raise LimitError("payload_budget")
            if preflight:
                return None
            # Request-local correlation only; not a claim of anonymization.
            return hmac.new(self._salt, value.encode("utf-8"), hashlib.sha256).hexdigest()
        raise LimitError("invalid_schema")

    def record(self, stage, data):
        with self._lock:
            if self._owner != _owner():
                self.fail("owner_mismatch")
                return
            if len(self.events) >= self.max_events:
                self.fail("max_events")
                return
            if self.bytes_used >= self.max_bytes:
                self.fail("max_bytes")
                return
            if type(stage) is not str or stage not in SCHEMAS:
                self.fail("unknown_stage")
                return
            try:
                self._work = self._cost = 0
                self._project(data, SCHEMAS[stage], preflight=True)
                self._work = self._cost = 0
                event = {"stage": stage, "data": self._project(data, SCHEMAS[stage])}
                size = len(json.dumps(event, allow_nan=False).encode("utf-8"))
                if size > self.max_bytes - self.bytes_used:
                    raise LimitError("max_bytes")
                self.events.append(event)
                self.bytes_used += size
            except LimitError as error:
                self.fail(str(error))


@contextmanager
def trace_request(collector):
    if type(collector) is not MemoryTrace:
        raise TypeError("MemoryTrace required")
    with collector._lock:
        allowed = not collector._used
        if allowed:
            collector._used = True
            collector._owner = _owner()
        else:
            collector.fail("collector_reused")
    token = _ACTIVE.set(collector if allowed else None)
    try:
        yield collector
    finally:
        _ACTIVE.reset(token)


def enabled():
    collector = _ACTIVE.get()
    if collector is None:
        return False
    if collector._owner != _owner():
        collector.fail("owner_mismatch")
        return False
    return True


def emit(stage, **data):
    if not enabled():
        return
    collector = _ACTIVE.get()
    try:
        collector.record(stage, data)
    except Exception:
        collector.fail("collector_error")


def generation_metadata(result):
    fields = tuple(META)
    metadata = {field: result.get(field) for field in fields}
    return metadata

