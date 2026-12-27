"""Run and score the automatic parts of the independent QA benchmark.

This runner calls the current CLI once per gold question and stores raw
responses. It computes routing, out-of-scope, evidence chunk hit@k when the
service exposes source chunks, quote verification, and latency. Human answer
correctness/completeness/faithfulness remain explicit review fields rather
than being scored by the same model that generated the answer.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "evaluation" / "qa_gold_v1.json"
RAW = ROOT / "evaluation" / "qa_runs_v1.jsonl"
OUT = ROOT / "evaluation" / "qa_automatic_report_v1.json"
PYTHON = sys.executable


def parse_json(stdout: str, stderr: str) -> dict:
    # The Neo4j driver may emit warning text around the CLI JSON. Search each
    # stream independently and decode an object without requiring trailing text.
    for text in (stdout, stderr, stdout + "\n" + stderr):
        for match in re.finditer(r"\{", text):
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[match.start():])
                if isinstance(obj, dict) and "question" in obj and "status" in obj:
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No JSON response found: {(stdout + stderr)[-500:]}")


def main() -> None:
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    rows = []
    with RAW.open("w", encoding="utf-8") as raw_file:
        for q in gold["questions"]:
            started = time.perf_counter()
            try:
                proc = subprocess.run(
                    [PYTHON, str(ROOT / "ask.py"), "--json", q["question"]],
                    cwd=ROOT, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=180,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
                elapsed_ms = round((time.perf_counter() - started) * 1000)
                try: response = parse_json(proc.stdout, proc.stderr)
                except ValueError as exc:
                    response = {"status": "RUN_ERROR", "error": str(exc), "raw_tail": (proc.stdout + proc.stderr)[-1000:]}
                row = {"id": q["id"], "question": q["question"], "category": q["category"], "difficulty": q["difficulty"], "gold": q, "response": response, "runner_elapsed_ms": elapsed_ms, "returncode": proc.returncode}
            except subprocess.TimeoutExpired:
                row = {"id": q["id"], "question": q["question"], "category": q["category"], "difficulty": q["difficulty"], "gold": q, "response": {"status": "TIMEOUT"}, "runner_elapsed_ms": 180000, "returncode": None}
            raw_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw_file.flush()
            rows.append(row)
            print(q["id"], row["response"].get("status"), row["response"].get("processing_time_ms", row["runner_elapsed_ms"]))

    evaluated = [r for r in rows if r["response"].get("status") not in {"RUN_ERROR", "TIMEOUT"}]
    in_scope = [r for r in rows if r["category"] != "out-of-scope"]
    oos = [r for r in rows if r["category"] == "out-of-scope"]
    # Routing is checked against expected families, not merely presence of a value.
    # Fact/event questions intentionally allow A/C/E because their wording does not
    # uniquely determine the traversal family; these rows are reported separately.
    expected_types = {
        "definition": {"A"}, "list": {"C"}, "causal": {"D"},
        "comparison": {"B"}, "relation": {"B"}, "out-of-scope": {"F"},
        "fact": {"A", "C", "E"}, "event": {"A", "C", "E"},
        "multi-hop": {"B", "C", "E"},
    }
    def trace_ids(r):
        response = r["response"]
        trace = response.get("details", {}).get("retrieval_trace", {})
        return trace.get("final_context_ids") or response.get("sources", [])
    def source_hit(r, k):
        gold_ids = {e["chunk_id"] for e in r["gold"].get("evidence", [])}
        return bool(gold_ids & set(trace_ids(r)[:k])) if gold_ids else None
    def routing_hit(r):
        allowed = expected_types.get(r["gold"].get("category"), set())
        return r["response"].get("query_type") in allowed
    strict_routing = [r for r in evaluated if len(expected_types.get(r["gold"].get("category"), set())) == 1]
    routing = [routing_hit(r) for r in strict_routing]
    hits = {f"recall_at_{k}": sum(source_hit(r, k) is True for r in in_scope) / len(in_scope) for k in (1, 3, 5)}
    report = {
        "schema_version": "qa-auto-eval-v1", "gold_file": str(GOLD.relative_to(ROOT)), "raw_runs": str(RAW.relative_to(ROOT)),
        "questions": len(rows), "completed": len(evaluated), "timeouts": sum(r["response"].get("status") == "TIMEOUT" for r in rows),
        "routing_accuracy_strict": sum(routing) / len(routing) if routing else 0.0,
        "routing_evaluated_questions": len(strict_routing),
        "routing_ambiguous_categories": sorted({r["gold"].get("category") for r in evaluated
                                                  if len(expected_types.get(r["gold"].get("category"), set())) > 1}),
        "out_of_scope": {"total": len(oos), "correct_refusal": sum(r["response"].get("status") == "OUT_OF_SCOPE" for r in oos)},
        "retrieval": hits,
        "verified_quote_rate": sum(r["response"].get("verified_quotes", 0) > 0 for r in in_scope) / len(in_scope) if in_scope else 0.0,
        "status_counts": {s: sum(r["response"].get("status") == s for r in rows) for s in sorted({r["response"].get("status") for r in rows})},
        "human_review": {"required_fields": ["correctness_0_3", "completeness_0_3", "faithfulness_0_3", "citation_correct_0_1", "review_notes"], "template_file": "qa_human_review_v1.jsonl"},
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
