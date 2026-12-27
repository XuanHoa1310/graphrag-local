"""Memory-only trace tests. AST extraction avoids importing runtime dependencies."""
import ast
import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict, Counter
import copy
import json
import subprocess
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import query_trace as trace


def core_functions():
    tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name in {"_ollama_generate", "route_query"}]
    env = {"trace_emit": trace.emit, "trace_enabled": trace.enabled, "generation_metadata": trace.generation_metadata,
           "LLM_STATS": {"repeat_error": 0, "retry": 0, "gave_up": 0},
           "fold": str.casefold, "GLOBAL_HINTS": ("overview",), "HYBRID_HINTS": ("compare",)}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "fixture-core", "exec"), env)
    return env


class TraceTests(unittest.TestCase):
    def integrated_request(self, active, limit=256, generation_error=None):
        """Real local core methods; dependencies are deterministic Python fakes."""
        import re
        from collections import deque
        tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
        names = {"route_query", "parse_answer_items", "_ollama_generate"}
        methods = {"link_entities", "graph_facts", "retrieve", "build_context", "answer"}
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphRAG")
        selected += [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        env = {"trace_emit": trace.emit, "trace_enabled": trace.enabled,
               "generation_metadata": trace.generation_metadata, "json": json, "re": re,
               "deque": deque, "defaultdict": defaultdict, "Counter": Counter,
               "fold": str.casefold, "strip_accents": lambda s: s,
               "_word_in": lambda word, text: word in text, "_STOP_ENTITIES": set(), "ALIASES": {},
               "GLOBAL_HINTS": ("overview",), "HYBRID_HINTS": ("compare",),
               "select_community_levels": lambda q, route: [], "tokenize": str.split,
               "strip_question_frame": lambda q: q, "page_label": lambda p: str(p),
               "ANSWER_PROMPT": "{context} {question}", "ANSWER_MODEL": "fake",
               "ANSWER_NUM_CTX": 100, "ABSTAIN_TEXT": "abstain",
               "LLM_STATS": {"repeat_error": 0, "retry": 0, "gave_up": 0},
               "facts_in_quote": lambda *a: True, "judge_claim": lambda *a: "SUPPORTED"}
        exec(compile(ast.Module(body=selected, type_ignores=[]), "integrated-fixture", "exec"), env)
        calls = []
        class Vector:
            def tolist(self): return [1.0]
        class Matrix:
            def __init__(self, n): self.n = n
            def __matmul__(self, v): return [0.9] * self.n
        def encode(value, **kwargs):
            calls.append("fake_encode")
            return Matrix(len(value)) if isinstance(value, list) else Vector()
        class Graph:
            def nodes(self, data=False): return [("Seed", {})]
            def degree(self, node): return 1
            def __contains__(self, node): return node == "Seed"
        edges = [("Seed", "N" + str(i), i, {"relation": "r", "source_chunk": "c" + str(i),
                 "evidence": "EVIDENCE_MARKER", "pages": [1]}, "N" + str(i)) for i in range(3)]
        def generate(**kwargs):
            calls.append("fake_generate")
            if generation_error is not None: raise generation_error
            return {"response": json.dumps({"y": [
                {"noi_dung": "CLAIM_MARKER", "trich_dan": "QUOTE_MARKER", "doan": 1},
                {"noi_dung": "UNSOURCED_MARKER", "trich_dan": "MISSING_MARKER", "doan": 99}]}),
                "done": True, "done_reason": "stop", "eval_count": 10}
        rag = types.SimpleNamespace(G=Graph(), node_fold={"Seed": "seed"},
            HUB_DEGREE=30, EMBED_BATCH_SIZE=1, reranker=None, summaries_col=None, summaries={},
            ids=["c0", "c1", "c2"], chunks={"c" + str(i): {"text": "CONTEXT_MARKER", "pages": [1]} for i in range(3)},
            embed=types.SimpleNamespace(encode=encode),
            col=types.SimpleNamespace(query=lambda **kw: {"ids": [["c0", "c1", "c2"]], "distances": [[0.1, 0.2, 0.3]]}),
            bm25=types.SimpleNamespace(scores=lambda q: [3, 2, 1]),
            _kg_edges=lambda node: edges if node == "Seed" else [],
            _locate_quote=lambda quote, *a: (quote, 1, 100) if quote == "QUOTE_MARKER" else (None, None, 0))
        for name in methods - {"build_context"}:
            setattr(rag, name, types.MethodType(env[name], rag))
        rag.build_context = env["build_context"]
        collector = trace.MemoryTrace("integrated", max_events=limit)
        from contextlib import nullcontext
        with patch.dict(sys.modules, {"ollama": types.SimpleNamespace(generate=generate)}):
            with trace.trace_request(collector) if active else nullcontext():
                ret = rag.retrieve("Seed QUESTION_MARKER", k_final=2)
                result = rag.answer("Seed QUESTION_MARKER", ret=ret)
        return result, ret, collector, calls

    def test_integrated_local_request_parity_lineage_and_sensitive_exclusion(self):
        plain, plain_ret, _, plain_calls = self.integrated_request(False)
        result, ret, collector, calls = self.integrated_request(True)
        self.assertTrue(plain == result and plain_ret == ret and plain_calls == calls, "integration parity violation")
        self.assertFalse(collector.incomplete, "unexpected incomplete trace")
        stages = [e["stage"] for e in collector.events]
        for stage in ("routing", "retrieval.lexical", "bfs.selected", "retrieval.fusion",
                      "retrieval.ranked", "retrieval.filtered", "context", "generation.result",
                      "generation.parse", "answer.verification"):
            self.assertIn(stage, stages)
        event = lambda stage: next(e["data"] for e in collector.events if e["stage"] == stage)
        facts = event("bfs.selected")["facts"]
        context = event("context")["sources"]
        claims = event("answer.verification")
        self.assertEqual(len(facts), 3)
        self.assertEqual(len(context), 2)
        self.assertEqual(len(claims["kept"]), 1)
        self.assertEqual(len(claims["dropped"]), 1)
        self.assertEqual(claims["kept"][0]["chunk_id"], context[0]["chunk_id"])
        self.assertNotIn("chunk_id", claims["dropped"][0])
        self.assertEqual(event("retrieval.reports")["report_ids"], [])
        encoded = json.dumps(collector.events)
        for marker in ("QUESTION_MARKER", "CONTEXT_MARKER", "CLAIM_MARKER", "QUOTE_MARKER", "EVIDENCE_MARKER", "UNSOURCED_MARKER", "MISSING_MARKER"):
            self.assertFalse(marker in encoded, "sensitive-data exclusion violation")

    def test_integrated_incomplete_request_still_completes(self):
        plain, ret, _, calls = self.integrated_request(False)
        observed, observed_ret, collector, observed_calls = self.integrated_request(True, limit=1)
        self.assertTrue(plain == observed and ret == observed_ret and calls == observed_calls, "limit parity violation")
        self.assertTrue(collector.incomplete)
        self.assertIn("max_events", collector.reasons)

    def test_integrated_original_generation_exception_no_success_claims(self):
        error = RuntimeError("EXCEPTION_MARKER")
        for active in (False, True):
            with self.assertRaises(RuntimeError) as caught:
                self.integrated_request(active, generation_error=error)
            self.assertTrue(caught.exception is error, "exception identity violation")

    def test_evaluator_callback_is_not_supported(self):
        # Document the gate: a callback is not invoked or exception-isolated by this API.
        calls = []
        def evaluator():
            calls.append(True)
            raise RuntimeError("EXCEPTION_MARKER")
        collector = trace.MemoryTrace("unsupported-evaluator")
        with trace.trace_request(collector):
            trace.assess_fixture(evaluator)
        self.assertEqual(calls, [])
        self.assertTrue(all(e["data"]["status"] == "unknown" for e in collector.events))

    def bfs_fixture(self, edges, degrees=None, max_facts=8, scores=None):
        from collections import deque
        tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphRAG")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "graph_facts")
        env = {"trace_emit": trace.emit, "trace_enabled": trace.enabled, "fold": str.casefold, "deque": deque}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "fixture-bfs", "exec"), env)
        calls, encoded = [], []
        class Matrix:
            def __init__(self, size): self.size = size
            def __matmul__(self, other): return scores[:self.size] if scores is not None else [0.9] * self.size
        def neighbors(node):
            calls.append(node)
            return edges.get(node, [])
        def encode(texts, **kw):
            encoded.append(len(texts))
            return Matrix(len(texts))
        rag = types.SimpleNamespace(G=types.SimpleNamespace(degree=lambda n: (degrees or {}).get(n, 1)),
            HUB_DEGREE=30, EMBED_BATCH_SIZE=1, _kg_edges=neighbors,
            embed=types.SimpleNamespace(encode=encode))
        collector = trace.MemoryTrace("bfs")
        with trace.trace_request(collector):
            result = env["graph_facts"](rag, ["A"], object(), max_facts=max_facts)
        return result, collector, calls, encoded

    @staticmethod
    def edge(a, b, key=0):
        return (a, b, key, {"relation": "r", "source_chunk": "c" + str(key), "pages": [1]}, b)

    def test_bfs_hop_limit_does_not_discover_unexpanded_edges(self):
        result, collector, calls, _ = self.bfs_fixture({
            "A": [self.edge("A", "B")], "B": [self.edge("B", "C", 1)],
            "C": [self.edge("C", "D", 2)]})
        self.assertEqual(calls, ["A", "B"])
        self.assertEqual(len(result), 2)
        self.assertTrue(any(e["data"].get("reason") == "hop_limit" for e in collector.events))
        self.assertEqual(len([e for e in collector.events if e["stage"] == "bfs.candidate"]), 2)

    def test_bfs_hub_limit_is_expansion_not_candidate_rejection(self):
        result, collector, calls, _ = self.bfs_fixture({
            "A": [self.edge("A", "B")], "B": [self.edge("B", "C", 1)]}, {"B": 31})
        self.assertEqual(calls, ["A"])
        self.assertEqual(len(result), 1)
        self.assertTrue(any(e["data"].get("reason") == "hub_degree" for e in collector.events))

    def test_bfs_visited_edge_can_still_be_candidate(self):
        back = ("B", "A", 1, {"relation": "r", "source_chunk": "c1"}, "A")
        result, collector, calls, _ = self.bfs_fixture({"A": [self.edge("A", "B")], "B": [back]})
        self.assertEqual(len(result), 2)
        self.assertEqual(calls, ["A", "B"])
        self.assertTrue(any(e["data"].get("reason") == "visited" for e in collector.events))

    def test_bfs_duplicate_edge_not_duplicate_fact(self):
        edge = self.edge("A", "B")
        result, collector, _, _ = self.bfs_fixture({"A": [edge, edge]})
        self.assertEqual(len(result), 1)
        self.assertTrue(any(e["data"].get("reason") == "edge_dedup" for e in collector.events))

    def test_bfs_cap_before_scoring_and_rank_after_scoring(self):
        edges = [self.edge("A", "B" + str(i), i) for i in range(601)]
        result, collector, _, encoded = self.bfs_fixture({"A": edges}, max_facts=1)
        self.assertEqual(encoded, [600])
        self.assertEqual(len(result), 1)
        decisions = [e["data"]["decision"] for e in collector.events if e["stage"] == "bfs.candidate"]
        self.assertIn("candidate_cap", decisions)
        self.assertIn("selected", decisions)
        self.assertIn("fact_rank", decisions)
        self.assertTrue(collector.incomplete)
        self.assertIn("max_events", collector.reasons)

    def test_bfs_score_top_fact_not_context_membership(self):
        result, collector, _, _ = self.bfs_fixture({"A": [self.edge("A", "B", 0), self.edge("A", "C", 1)]},
                                                 max_facts=1, scores=[0.2, 0.9])
        self.assertEqual(result[0]["chunk_id"], "c1")
        self.assertEqual(result[0]["score"], 0.9)
        self.assertFalse(any(e["stage"] == "context" for e in collector.events))
        self.assertEqual([e["data"]["decision"] for e in collector.events if e["stage"] == "bfs.candidate"],
                         ["selected", "fact_rank"])

    def test_rubric_named_cases_per_aspect(self):
        cases = {
            "supported": ("covered", "covered", "covered", ["c1"], False),
            "no_evidence": ("missing_evidence", "not_covered", "unknown", [], False),
            "keyword_only": ("unknown", "not_covered", "unknown", [], False),
            "schools_list_only_A2": ("unknown", "not_covered", "unknown", [], False),
            "mentioned_without_source": ("missing_evidence", "covered", "unknown", [], False),
            "contradiction": ("unknown", "covered", "unknown", ["c1", "c2"], True),
            "not_run_or_error": ("unknown", "unknown", "unknown", [], False)}
        for aspect in ("A1", "A2", "A3"):
            for name, (context, generation, grounding, sources, conflict) in cases.items():
                if name == "schools_list_only_A2" and aspect != "A2": continue
                with self.subTest(aspect=aspect, case=name):
                    rubric = {(aspect, axis): {"status": status, "source_ids": sources,
                              "conflict": conflict if axis != "generation_coverage" else False}
                              for axis, status in zip(("context_evidence", "generation_coverage", "grounding"),
                                                      (context, generation, grounding))}
                    before = copy.deepcopy(rubric)
                    collector = trace.MemoryTrace("rubric")
                    with trace.trace_request(collector): trace.assess_fixture(rubric)
                    observed = {e["data"]["axis"]: e["data"]["status"] for e in collector.events
                                if e["data"]["aspect"] == aspect}
                    self.assertEqual(observed, dict(zip(("context_evidence", "generation_coverage", "grounding"),
                                                       (context, generation, grounding))))
                    self.assertEqual(before, rubric)

    def test_lineage_same_chunk_across_allowed_stage_schemas(self):
        collector = trace.MemoryTrace("lineage")
        passage = {"chunk_id": "c1", "n": 1, "score": 0.8, "pages": [1]}
        with trace.trace_request(collector):
            trace.emit("retrieval.fusion", dense=["c1"], pool=["c1"])
            trace.emit("retrieval.ranked", ranked=[("c1", 0.8)], top=[("c1", 0.8)])
            trace.emit("retrieval.filtered", passages=[passage])
            trace.emit("context", sources=[passage])
            trace.emit("answer.claim", claim={"passage": 1, "chunk_id": "c1"}, source_ids=["c1"], kept=True)
            trace.emit("answer.claim", claim={"passage": None}, source_ids=[], kept=False, reason="quote_missing")
        data = [e["data"] for e in collector.events]
        token = data[0]["dense"][0]
        self.assertEqual(data[1]["ranked"][0][0], token)
        self.assertEqual(data[2]["passages"][0]["chunk_id"], token)
        self.assertEqual(data[3]["sources"][0]["chunk_id"], token)
        self.assertEqual(data[4]["source_ids"], [token])
        self.assertEqual(data[5]["source_ids"], [])
        self.assertNotIn("chunk_id", data[5]["claim"])

    def test_exact_and_exceeded_event_byte_and_item_limits(self):
        collector = trace.MemoryTrace("events", max_events=1)
        with trace.trace_request(collector):
            trace.emit("cli.entry")
            self.assertFalse(collector.incomplete)
            trace.emit("cli.entry")
        self.assertIn("max_events", collector.reasons)
        self.assertEqual(len(collector.events), 1)
        collector = trace.MemoryTrace("items", max_items=2)
        with trace.trace_request(collector):
            trace.emit("retrieval.seeds", seeds=["a", "b"])
            self.assertFalse(collector.incomplete)
            trace.emit("retrieval.seeds", seeds=["a", "b", "c"])
        self.assertIn("max_items", collector.reasons)
        collector = trace.MemoryTrace("bytes", max_bytes=200)
        with trace.trace_request(collector):
            trace.emit("cli.entry")
            self.assertFalse(collector.incomplete)
            while not collector.incomplete: trace.emit("cli.entry")
        self.assertLessEqual(collector.bytes_used, 200)
        self.assertTrue({"payload_budget", "max_bytes"} & collector.reasons)

    def test_parse_diagnostics_without_raw(self):
        import re
        tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
        method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_answer_items")
        env = {"trace_emit": trace.emit, "trace_enabled": trace.enabled, "json": json, "re": re}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "fixture-parser", "exec"), env)
        for raw, status in [('[]', 'valid_empty'), ('{"y": [{"noi_dung": "private"}]}', 'complete'),
                            ('broken {"noi_dung": "private"}', 'salvage'), ('broken', 'failed')]:
            c = trace.MemoryTrace("parse")
            plain = env["parse_answer_items"](raw)
            with trace.trace_request(c):
                self.assertEqual(env["parse_answer_items"](raw), plain)
            self.assertEqual(c.events[0]["data"]["status"], status)
            self.assertNotIn("private", json.dumps(c.events))

    def test_aspect_fixture_coverage_missing_keyword_and_conflict(self):
        for status, conflict, sources, expected in [
                ("covered", False, ["c1"], "covered"),
                ("not_covered", False, [], "not_covered"),
                ("covered", False, [], "unknown"),
                ("covered", True, ["c1"], "unknown"),
                ("missing_evidence", False, [], "missing_evidence")]:
            rubric = {(a, axis): {"status": status, "source_ids": sources, "conflict": conflict,
                                 "keyword_only": "private"}
                      for a in ("A1", "A2", "A3")
                      for axis in ("context_evidence", "generation_coverage", "grounding")}
            before = copy.deepcopy(rubric)
            c = trace.MemoryTrace("aspects")
            with trace.trace_request(c):
                trace.assess_fixture(rubric)
            self.assertEqual(rubric, before)
            self.assertEqual(len(c.events), 9)
            self.assertEqual(c.events[0]["data"]["status"], expected)
            self.assertNotIn("private", json.dumps(c.events))

    def test_evaluator_disabled_does_not_inspect_input(self):
        class Poison:
            def get(self, *a): raise AssertionError("evaluated")
        trace.assess_fixture(Poison())

    def test_incomplete_aspects_unknown(self):
        c = trace.MemoryTrace("incomplete")
        c.fail("fixture_limit")
        with trace.trace_request(c):
            trace.assess_fixture({("A1", "context_evidence"): {"status": "covered", "source_ids": ["c1"]}})
        self.assertTrue(all(e["data"]["status"] == "unknown" for e in c.events))

    def test_bfs_mock_parity(self):
        from collections import deque
        tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphRAG")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "graph_facts")
        env = {"trace_emit": trace.emit, "trace_enabled": trace.enabled, "fold": str.casefold, "deque": deque}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "fixture-bfs", "exec"), env)
        class Matrix:
            def __init__(self, size): self.size = size
            def __matmul__(self, other): return [0.9] * self.size
        edge = ("A", "B", 0, {"relation": "r", "source_chunk": "c1", "pages": [1], "evidence": "private"})
        rag = types.SimpleNamespace(G=types.SimpleNamespace(degree=lambda n: 1), HUB_DEGREE=30, EMBED_BATCH_SIZE=1,
                                    _kg_edges=lambda n: [(*edge, "B" if n == "A" else "A")],
                                    embed=types.SimpleNamespace(encode=lambda texts, **k: Matrix(len(texts))))
        plain = env["graph_facts"](rag, ["A"], object())
        c = trace.MemoryTrace("bfs")
        with trace.trace_request(c):
            observed = env["graph_facts"](rag, ["A"], object())
        self.assertEqual(plain, observed)
        self.assertTrue(any(e["stage"] == "bfs.pruned" for e in c.events))
        self.assertFalse(c.incomplete, c.reasons)

    def test_dashboard_and_cli_mock_parity(self):
        import io
        import threading
        from contextlib import redirect_stdout
        ret = {"route": "local", "community_levels": [], "dense_relevance": 0.8,
               "report_relevance": 0.0, "relevance_threshold": 0.42, "abstain": False,
               "passages": [{"n": 1, "chunk_id": "c1", "score": 0.8, "text": "private", "pages": [1]}]}
        result = {"answer": "fixture", "claims": [], "dropped": [], "abstained": False}
        for filename, name in [("dashboard.py", "query"), ("ask.py", "ask")]:
            tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
            method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            def run(active):
                rag = types.SimpleNamespace(reranker=None, embed=None,
                    retrieve=lambda *a, **k: copy.deepcopy(ret),
                    retrieve_with_global_points=lambda *a, **k: copy.deepcopy(ret),
                    answer=lambda *a, **k: copy.deepcopy(result))
                clock = types.SimpleNamespace(perf_counter=lambda: 1.0)
                env = {"QUERY_LOCK": threading.Lock(), "time": clock, "ENGINE": rag,
                       "engine": lambda: rag, "graph_data": lambda *a: {},
                       "passage_payload": lambda p, *a, **k: copy.deepcopy(p),
                       "CONFIG": {"model": "mock"}, "release_memory": lambda: None,
                       "ensure_ollama": lambda: None, "PROJECT_DIR": ROOT,
                       "load_embedding_model": lambda c: object(),
                       "core": types.SimpleNamespace(load_pipeline_engine=lambda *a: rag),
                       "show_query_graph": lambda *a, **k: None, "json": json,
                       "datetime": types.SimpleNamespace(now=lambda: types.SimpleNamespace(isoformat=lambda **k: "fixed"))}
                exec(compile(ast.Module(body=[method], type_ignores=[]), "fixture-boundary", "exec"), env)
                from contextlib import nullcontext
                c = trace.MemoryTrace(name)
                with redirect_stdout(io.StringIO()), trace.trace_request(c) if active else nullcontext():
                    answer = env[name]({"question": "fixture"}) if name == "query" else env[name]("fixture")
                self.assertFalse(c.incomplete, c.reasons)
                return answer
            self.assertEqual(run(False), run(True), filename)

    def test_business_ast_matches_git_baseline(self):
        class RemoveTrace(ast.NodeTransformer):
            def visit_ImportFrom(self, node):
                return None if node.module == "query_trace" else node
            def visit_If(self, node):
                if isinstance(node.test, ast.Call) and isinstance(node.test.func, ast.Name) and node.test.func.id == "trace_enabled":
                    return None
                return self.generic_visit(node)
        for filename, names in [("graphrag_core.py", {"answer", "graph_facts", "retrieve", "link_entities", "_emb_link", "build_context"}),
                                ("dashboard.py", {"query"}), ("ask.py", {"ask"})]:
            baseline = subprocess.run(["git", "--no-optional-locks", "show", "HEAD:" + filename],
                                      cwd=ROOT, check=True, capture_output=True, encoding="utf-8").stdout
            current = (ROOT / filename).read_text(encoding="utf-8")
            def extract(source):
                tree = RemoveTrace().visit(ast.parse(source))
                return {n.name: ast.dump(n, include_attributes=False) for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name in names}
            self.assertEqual(extract(baseline), extract(current), filename)

    def test_answer_mock_parity_and_source_events(self):
        tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphRAG")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "answer")
        env = {"trace_emit": trace.emit, "trace_enabled": trace.enabled, "fold": str.casefold,
               "ANSWER_PROMPT": "{context} {question}", "ANSWER_MODEL": "mock", "ANSWER_NUM_CTX": 100,
               "ABSTAIN_TEXT": "abstain", "page_label": lambda p: str(p),
               "_ollama_generate": lambda **k: {"response": "mock"},
               "parse_answer_items": lambda r: [{"noi_dung": "supported", "trich_dan": "long quote fixture", "doan": 1},
                                                {"noi_dung": "rejected", "trich_dan": "long quote fixture", "doan": 1}],
               "facts_in_quote": lambda *a: True,
               "judge_claim": lambda claim, *a: "SUPPORTED" if claim == "supported" else "NOT_ENOUGH_INFO"}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "fixture-answer", "exec"), env)
        rag = types.SimpleNamespace(build_context=lambda r: "fixture context",
                                    _locate_quote=lambda *a: ("long quote fixture", 1, 100))
        ret = {"abstain": False, "passages": [{"n": 1, "chunk_id": "c1", "pages": [1]}]}
        with patch.dict(sys.modules, {"ollama": types.SimpleNamespace()}):
            plain = env["answer"](rag, "fixture", ret=copy.deepcopy(ret))
            c = trace.MemoryTrace("answer")
            with trace.trace_request(c):
                observed = env["answer"](rag, "fixture", ret=copy.deepcopy(ret))
        self.assertEqual(plain, observed)
        claims = [e["data"] for e in c.events if e["stage"] == "answer.claim"]
        self.assertEqual([x["kept"] for x in claims], [True, False])
        self.assertTrue(all(x["source_ids"] for x in claims))
        self.assertFalse(c.incomplete, c.reasons)

    def test_disabled_never_projects_hashes_or_reads_metadata(self):
        env = core_functions()
        with (patch.object(trace.MemoryTrace, "_project", side_effect=AssertionError("projection")),
              patch.object(trace.hmac, "new", side_effect=AssertionError("hash")),
              patch.dict(sys.modules, {"ollama": types.SimpleNamespace(generate=lambda **k: {"response": "same"})})):
            env["generation_metadata"] = lambda r: self.fail("metadata when disabled")
            self.assertEqual(env["_ollama_generate"](), {"response": "same"})

    def test_allowlist_unknown_nested_and_cycles(self):
        cycle = {}; cycle["self"] = cycle
        c = trace.MemoryTrace("one")
        with trace.trace_request(c):
            trace.emit("context", sources=[{"chunk_id": "c1", "text": "secret", "unknown": cycle}],
                       raw="secret", exception=RuntimeError("secret"))
        self.assertFalse(c.incomplete)
        self.assertNotIn("secret", json.dumps(c.events))
        self.assertNotIn("unknown", json.dumps(c.events))

    def test_limits_before_hash(self):
        cases = [(dict(max_string=2), {"seeds": ["long"]}, "max_string"),
                 (dict(max_items=1), {"seeds": ["a", "b"]}, "max_items"),
                 (dict(max_bytes=100), {"seeds": ["a"]}, "payload_budget"),
                 (dict(max_fields=1), {"seeds": [], "extra": 1}, "max_fields"),
                 (dict(max_depth=0), {"seeds": []}, "max_depth")]
        for options, payload, reason in cases:
            c = trace.MemoryTrace("one", **options)
            with trace.trace_request(c), patch.object(trace.hmac, "new", side_effect=AssertionError("hash before check")):
                trace.emit("retrieval.seeds", **payload)
            self.assertIn(reason, c.reasons)
            self.assertEqual(c.events, [])

    def test_threads_and_shared_collector(self):
        def run(i):
            c = trace.MemoryTrace(str(i))
            with trace.trace_request(c):
                trace.emit("cli.entry")
            return c
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, range(2)))
        self.assertTrue(all(len(c.events) == 1 for c in results))
        with trace.trace_request(results[0]):
            trace.emit("cli.entry")
        self.assertIn("collector_reused", results[0].reasons)

    def test_inherited_task_rejected_independent_tasks_work(self):
        async def run():
            parent = trace.MemoryTrace("parent")
            async def child():
                trace.emit("cli.entry")
                own = trace.MemoryTrace("child")
                with trace.trace_request(own):
                    trace.emit("cli.entry")
                return own
            with trace.trace_request(parent):
                own = await asyncio.create_task(child())
            return parent, own
        parent, own = asyncio.run(run())
        self.assertIn("owner_mismatch", parent.reasons)
        self.assertEqual(parent.events, [])
        self.assertEqual(len(own.events), 1)

    def test_retry_and_original_exception(self):
        for active in (False, True):
            env = core_functions()
            calls = []
            def generate(**kw):
                calls.append(kw)
                if len(calls) == 1:
                    raise RuntimeError("repeat limit")
                return {"response": "ok"}
            from contextlib import nullcontext
            with patch.dict(sys.modules, {"ollama": types.SimpleNamespace(generate=generate)}):
                with trace.trace_request(trace.MemoryTrace("one")) if active else nullcontext():
                    self.assertEqual(env["_ollama_generate"](options={"temperature": 0, "num_predict": 600}), {"response": "ok"})
            self.assertEqual(calls[0]["options"], {"temperature": 0, "num_predict": 600})
            self.assertEqual(calls[1]["options"]["num_predict"], 400)
            error = RuntimeError("original")
            with patch.dict(sys.modules, {"ollama": types.SimpleNamespace(generate=lambda **k: (_ for _ in ()).throw(error))}):
                with trace.trace_request(trace.MemoryTrace("error")), self.assertRaises(RuntimeError) as caught:
                    env["_ollama_generate"]()
            self.assertIs(caught.exception, error)

    def test_real_retrieval_same_scores_order_and_provenance(self):
        tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphRAG")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "retrieve")
        env = {"trace_emit": trace.emit, "trace_enabled": trace.enabled, "route_query": lambda q: "local",
               "select_community_levels": lambda q, r: [], "defaultdict": defaultdict,
               "Counter": Counter, "tokenize": str.split, "strip_question_frame": lambda q: q}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "fixture-retrieve", "exec"), env)
        class Vector:
            def tolist(self):
                return [1.0]
        edge = {"subject": "A", "object": "B", "edge_key": 7, "chunk_id": "c2",
                "traversal_from": "B", "traversal_to": "A", "evidence": "private document"}
        rag = types.SimpleNamespace(
            embed=types.SimpleNamespace(encode=lambda *a, **k: Vector()),
            col=types.SimpleNamespace(query=lambda **k: {"ids": [["c1", "c2"]], "distances": [[0.1, 0.2]]}),
            bm25=types.SimpleNamespace(scores=lambda q: [2, 1]), ids=["c1", "c2"],
            link_entities=lambda q: ["A"], graph_facts=lambda *a: [{"chunk_id": "c2", "path_edges": [edge]}],
            reranker=None, summaries_col=None, summaries={},
            chunks={c: {"text": "private document", "pages": [1]} for c in ["c1", "c2"]})
        plain = env["retrieve"](rag, "fixture")
        collector = trace.MemoryTrace("one")
        with trace.trace_request(collector):
            traced = env["retrieve"](rag, "fixture")
        self.assertEqual(plain, traced)
        event = next(e for e in collector.events if e["stage"] == "bfs.selected")
        self.assertEqual(len(event["data"]["facts"][0]["path_edges"][0]["edge_key"]), 64)
        self.assertNotIn("private document", json.dumps(collector.events))

    def test_disabled_no_collector(self):
        trace.emit("ignored", text="private document")
        self.assertIsNone(trace._ACTIVE.get())

    def test_redaction_provenance_and_detached_copy(self):
        data = {"facts": [{"subject": "A", "object": "B", "edge_key": 0,
                "chunk_id": "c1", "pages": [2], "evidence": "private document",
                "traversal_from": "B", "traversal_to": "A"}],
                "reason": "quote_mismatch", "api_key": "secret-value"}
        before = copy.deepcopy(data)
        collector = trace.MemoryTrace("one")
        with trace.trace_request(collector):
            trace.emit("bfs.selected", **data)
        self.assertEqual(data, before)
        saved = collector.events[0]["data"]
        self.assertEqual(len(saved["facts"][0]["edge_key"]), 64)
        self.assertEqual(len(saved["facts"][0]["chunk_id"]), 64)
        self.assertNotIn("reason", saved)
        self.assertNotIn("private document", json.dumps(saved))
        self.assertNotIn("secret-value", json.dumps(saved))
        data["facts"][0]["pages"].append(9)
        self.assertEqual(saved["facts"][0]["pages"], [2])

    def test_context_raw_never_stored(self):
        collector = trace.MemoryTrace("one")
        with trace.trace_request(collector):
            trace.emit("context", context="document", response="raw answer")
        encoded = json.dumps(collector.events)
        self.assertNotIn("document", encoded)
        self.assertNotIn("raw answer", encoded)

    def test_request_isolation_and_restore(self):
        a, b = trace.MemoryTrace("a"), trace.MemoryTrace("b")
        with trace.trace_request(a):
            trace.emit("cli.entry")
            with trace.trace_request(b):
                trace.emit("context")
            trace.emit("cli.final")
        self.assertEqual([e["stage"] for e in a.events], ["cli.entry", "cli.final"])
        self.assertEqual([e["stage"] for e in b.events], ["context"])
        self.assertIsNone(trace._ACTIVE.get())

    def test_metadata_unknown(self):
        result = trace.generation_metadata({"eval_count": 0})
        self.assertEqual(result["eval_count"], 0)
        self.assertIsNone(result["done_reason"])
        self.assertIsNone(result["done_reason"])

    def test_no_files_opened_by_collector(self):
        with patch("builtins.open", side_effect=AssertionError("disk forbidden")):
            with trace.trace_request(trace.MemoryTrace("one")):
                trace.emit("context", context="private")

    def test_event_limit_marks_incomplete(self):
        collector = trace.MemoryTrace("one", max_events=1)
        with trace.trace_request(collector):
            trace.emit("cli.entry")
            trace.emit("cli.final")
        self.assertTrue(collector.incomplete)
        self.assertEqual(len(collector.events), 1)

    def test_real_generation_wrapper_same_result_and_options(self):
        env = core_functions()
        calls = []
        def generate(**kwargs):
            calls.append(copy.deepcopy(kwargs))
            return {"response": "fixture answer", "eval_count": 3}
        with patch.dict(sys.modules, {"ollama": types.SimpleNamespace(generate=generate)}):
            plain = env["_ollama_generate"](model="mock", options={"temperature": 0})
            collector = trace.MemoryTrace("one")
            with trace.trace_request(collector):
                traced = env["_ollama_generate"](model="mock", options={"temperature": 0})
        self.assertEqual(plain, traced)
        self.assertEqual(calls[0], calls[1])
        self.assertNotIn("fixture answer", json.dumps(collector.events))

    def test_broken_collector_does_not_change_generation(self):
        class Broken:
            def record(self, *args):
                raise RuntimeError("private error")
        env = core_functions()
        with patch.dict(sys.modules, {"ollama": types.SimpleNamespace(
                generate=lambda **kwargs: {"response": "same"})}):
            collector = trace.MemoryTrace("broken")
            collector.record = Broken().record
            with trace.trace_request(collector):
                self.assertEqual(env["_ollama_generate"](), {"response": "same"})

    def test_router_same_with_trace(self):
        env = core_functions()
        for question in ("plain", "overview", "compare overview"):
            plain = env["route_query"](question)
            with trace.trace_request(trace.MemoryTrace("one")):
                self.assertEqual(env["route_query"](question), plain)


if __name__ == "__main__":
    unittest.main()
