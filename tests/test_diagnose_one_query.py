"""Only injected fakes; no model, database, network or application imports."""
import builtins
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import query_trace as trace
import diagnose_one_query as launcher


class LauncherTests(unittest.TestCase):
    def test_whole_envelope_budget_and_deterministic_prefix(self):
        fake = self.fake(overflow=True)
        result = launcher.run_fake_request(fake, "fixture", max_result_bytes=1200)
        encoded = launcher.serialize_metadata(result).encode("utf-8")
        self.assertLessEqual(len(encoded), 1200)
        self.assertEqual(json.loads(encoded), result)
        self.assertTrue(result["incomplete"])
        self.assertIn("max_events", result["reasons"])
        self.assertIn("result_payload_limit", result["reasons"])
        self.assertEqual(result["event_count"], len(result["events"]))
        self.assertEqual(result["events"], fake.collectors[0].events[:result["event_count"]])
        again = launcher.run_fake_request(self.fake(overflow=True), "fixture", max_result_bytes=1200)
        self.assertEqual(result, again)

    def test_returned_snapshot_detached_from_collector(self):
        fake = self.fake()
        result = launcher.run_fake_request(fake, "fixture")
        original = json.loads(launcher.serialize_metadata(result))
        result["events"][1]["data"]["item_count"] = 99
        result["events"].append({"stage": "caller"})
        self.assertEqual(fake.collectors[0].events[1]["data"]["item_count"], 1)
        self.assertEqual(len(fake.collectors[0].events), 2)
        self.assertEqual(original["events"][1]["data"]["item_count"], 1)

    def test_tiny_budget_fails_before_fake_calls(self):
        fake = self.fake()
        with self.assertRaisesRegex(ValueError, "metadata_envelope_exceeds_budget"):
            launcher.run_fake_request(fake, "fixture", max_result_bytes=1)
        self.assertEqual(fake.calls, [])

    def test_failure_status_and_reasons_survive_budget(self):
        fake = self.fake(fail="answer", overflow=True)
        result = launcher.run_fake_request(fake, "PRIVATE_QUESTION", max_result_bytes=1200)
        self.assertEqual(result["status"], "failed")
        self.assertIn("request_failed", result["reasons"])
        self.assertIn("max_events", result["reasons"])
        self.assertIn("result_payload_limit", result["reasons"])
        self.assertLessEqual(len(launcher.serialize_metadata(result).encode("utf-8")), 1200)
        self.assertFalse("PRIVATE" in launcher.serialize_metadata(result), "sensitive metadata")

    def lineage_fake(self, fail=False, overflow=False):
        class Fake:
            def retrieve(self, question):
                trace.emit("bfs.selected", facts=[{"chunk_id": "c1"}, {"chunk_id": "c2"}])
                trace.emit("retrieval.fusion", dense=["c1", "c2"], pool=["c1", "c2"])
                trace.emit("retrieval.ranked", ranked=[("c1", 0.9), ("c2", 0.8)], top=[("c1", 0.9)])
                trace.emit("retrieval.filtered", passages=[{"chunk_id": "c1", "n": 1, "score": 0.9}])
                if overflow:
                    for _ in range(257): trace.emit("cli.entry")
                return {"private": "PRIVATE_PASSAGE"}
            def answer(self, question, *, ret):
                trace.emit("context", sources=[{"chunk_id": "c1", "n": 1}], context="PRIVATE_CONTEXT")
                if fail: raise RuntimeError("PRIVATE_EXCEPTION")
                trace.emit("answer.claim", claim={"chunk_id": "c1", "text": "PRIVATE_CLAIM"},
                           source_ids=["c1"], kept=True, evidence="PRIVATE_EVIDENCE")
                return "PRIVATE_ANSWER"
        return Fake()

    def test_public_events_lineage_and_exclusion(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = launcher.run_fake_request(self.lineage_fake(), "PRIVATE_QUESTION")
        self.assertFalse(result["incomplete"])
        events = {e["stage"]: e["data"] for e in result["events"]}
        token = events["bfs.selected"]["facts"][0]["chunk_id"]
        excluded = events["bfs.selected"]["facts"][1]["chunk_id"]
        self.assertEqual(events["retrieval.fusion"]["pool"][0], token)
        self.assertEqual(events["retrieval.ranked"]["top"][0][0], token)
        self.assertEqual(events["retrieval.filtered"]["passages"][0]["chunk_id"], token)
        self.assertEqual(events["context"]["sources"][0]["chunk_id"], token)
        self.assertEqual(events["answer.claim"]["source_ids"], [token])
        self.assertNotIn(excluded, [p["chunk_id"] for p in events["context"]["sources"]])
        self.assertFalse("PRIVATE" in json.dumps(result), "sensitive metadata")
        self.assertEqual(output.getvalue(), "")
        self.assertLessEqual(len(result["events"]), 256)
        self.assertLessEqual(sum(len(json.dumps(e, allow_nan=False).encode("utf-8")) for e in result["events"]), 262144)
        self.assertTrue(all(set(e) == {"stage", "data"} for e in result["events"]))

    def test_public_partial_events_survive_failure(self):
        result = launcher.run_fake_request(self.lineage_fake(fail=True), "PRIVATE_QUESTION")
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["incomplete"])
        self.assertIn("context", [e["stage"] for e in result["events"]])
        self.assertNotIn("answer.claim", [e["stage"] for e in result["events"]])
        self.assertFalse("PRIVATE" in json.dumps(result), "sensitive metadata")

    def test_public_incomplete_is_not_absence_evidence(self):
        result = launcher.run_fake_request(self.lineage_fake(overflow=True), "fixture")
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["incomplete"])
        self.assertIn("max_events", result["reasons"])
        self.assertEqual(result["diagnosis_status"], "not_evaluated")
        self.assertNotIn("context", [e["stage"] for e in result["events"]])
        self.assertEqual(result["event_count"], len(result["events"]))

    def test_import_is_inert(self):
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"pipeline_common", "graphrag_core", "ollama", "chromadb",
                                      "sentence_transformers", "torch", "socket", "ask", "dashboard"}:
                raise AssertionError("forbidden dependency")
            return original(name, *args, **kwargs)
        spec = importlib.util.spec_from_file_location("launcher_import_fixture", ROOT / "diagnose_one_query.py")
        module = importlib.util.module_from_spec(spec)
        output = io.StringIO()
        with (patch("builtins.__import__", side_effect=guarded), contextlib.redirect_stdout(output), patch.object(trace, "MemoryTrace", side_effect=AssertionError("query on import"))):
            spec.loader.exec_module(module)
        self.assertEqual(output.getvalue(), "")

    def fake(self, fail=None, overflow=False):
        test = self
        class Fake:
            def __init__(self):
                self.calls = []
                self.collectors = []
                self.ret = {"fixture": object()}
            def retrieve(self, question, **kwargs):
                self.calls.append(("retrieve", question, kwargs))
                test.assertTrue(trace.enabled())
                self.collectors.append(trace._ACTIVE.get())
                trace.emit("cli.entry")
                if overflow:
                    for _ in range(257): trace.emit("cli.entry")
                if fail == "retrieve": raise RuntimeError("PRIVATE_EXCEPTION")
                return self.ret
            def answer(self, question, **kwargs):
                self.calls.append(("answer", question, kwargs))
                test.assertTrue(trace.enabled())
                test.assertIs(kwargs["ret"], self.ret)
                test.assertIs(trace._ACTIVE.get(), self.collectors[-1])
                trace.emit("answer.parsed", item_count=1)
                if fail == "answer": raise RuntimeError("PRIVATE_EXCEPTION")
                return {"answer": "PRIVATE_ANSWER"}
        return Fake()

    def test_scope_order_identity_and_fresh_collector(self):
        fake = self.fake()
        first = launcher.run_fake_request(fake, "PRIVATE_QUESTION")
        second = launcher.run_fake_request(fake, "PRIVATE_QUESTION")
        self.assertEqual([c[0] for c in fake.calls], ["retrieve", "answer"] * 2)
        self.assertEqual(fake.calls[0][2], {})
        self.assertIsNot(fake.collectors[0], fake.collectors[1])
        self.assertEqual(first["event_count"], 2)
        self.assertEqual(first, second)
        self.assertFalse(first["incomplete"])
        self.assertIsNone(trace._ACTIVE.get())

    def test_errors_no_retry_no_leak(self):
        for stage, expected in [("retrieve", ["retrieve"]), ("answer", ["retrieve", "answer"])]:
            fake = self.fake(fail=stage)
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                result = launcher.run_fake_request(fake, "PRIVATE_QUESTION")
            self.assertEqual([c[0] for c in fake.calls], expected)
            self.assertEqual(result["status"], "failed")
            self.assertTrue(result["incomplete"])
            self.assertFalse("PRIVATE" in repr(result), "sensitive metadata")
            self.assertEqual(output.getvalue(), "")
            self.assertIsNone(trace._ACTIVE.get())

    def test_incomplete_and_safe_reasons(self):
        fake = self.fake(overflow=True)
        result = launcher.run_fake_request(fake, "fixture")
        self.assertTrue(result["incomplete"])
        self.assertIn("max_events", result["reasons"])
        self.assertEqual(result["diagnosis_status"], "not_evaluated")

    def test_no_writes_or_output(self):
        fake = self.fake()
        output = io.StringIO()
        with (patch("builtins.open", side_effect=AssertionError("file access")), patch.object(Path, "write_text", side_effect=AssertionError("write")), patch.object(Path, "write_bytes", side_effect=AssertionError("write")), contextlib.redirect_stdout(output), contextlib.redirect_stderr(output)):
            result = launcher.run_fake_request(fake, "PRIVATE_QUESTION")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(output.getvalue(), "")

    def test_live_blocked_before_collector_or_engine(self):
        with patch.object(trace, "MemoryTrace", side_effect=AssertionError("collector")):
            for mode in ("live", None, "unknown"):
                self.assertEqual(launcher.run_fake_request(object(), "fixture", mode=mode)["status"], "blocked")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main(), 2)

    def test_collector_failure_not_successful_diagnosis(self):
        fake = self.fake()
        with patch.object(trace.MemoryTrace, "record", side_effect=RuntimeError("PRIVATE_EXCEPTION")):
            result = launcher.run_fake_request(fake, "fixture")
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["incomplete"])
        self.assertIn("collector_error", result["reasons"])
        self.assertFalse("PRIVATE" in repr(result), "sensitive metadata")


if __name__ == "__main__":
    unittest.main()
