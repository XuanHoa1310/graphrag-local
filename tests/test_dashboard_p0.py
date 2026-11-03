"""P0 display-contract tests; no models, Chroma clients or artifact writes."""
import copy
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
common = types.ModuleType("pipeline_common")
common.CONFIG = {"model": "not-loaded"}
common.PROJECT_DIR = ROOT / "workspace"
common.core = types.SimpleNamespace(page_label=lambda pages: "tr. " + ", ".join(map(str, pages)))
for name in ("ensure_ollama", "load_embedding_model", "release_memory", "stop_ollama_model"):
    setattr(common, name, Mock(side_effect=AssertionError("Unexpected runtime/model call")))
spec = importlib.util.spec_from_file_location("dashboard_under_test", ROOT / "dashboard.py")
dashboard = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"pipeline_common": common}):
    spec.loader.exec_module(dashboard)


def fixture():
    graph = nx.MultiDiGraph()
    graph.add_edge("A", "B", key=0, relation="first", source_chunk="c1", pages=[1], evidence="evidence one")
    graph.add_edge("C", "B", key=7, id="stored-id", relation="second", source_chunk="c2", pages=[2], evidence="evidence two")
    for node in graph:
        graph.nodes[node]["type"] = "concept"
    steps = [dict(subject="A", object="B", edge_key=0, traversal_from="A", traversal_to="B"),
             dict(subject="C", object="B", edge_key=7, traversal_from="B", traversal_to="C")]
    retrieval = dict(seeds=["A"], facts=[dict(subject="C", object="B", relation="second", hop=2,
                     path=["A", "B", "C"], path_edges=steps, chunk_id="c2", pages=[2])],
                     dense_ids=["c1", "zero"], passages=[
                         dict(chunk_id="c1", text="one", pages=[1], score=0.6),
                         dict(chunk_id="c2", text="two", pages=[2], score=0.0),
                         dict(chunk_id="zero", text="real zero", pages=[3], score=0.0)])
    rag = types.SimpleNamespace(G=graph, reranker=None)
    return rag, retrieval


def contract_fixture():
    rag, retrieval = fixture()
    result = dict(claims=[dict(chunk_id="c1", quote="quote one", match=100.0, verdict="SUPPORTED")])
    return dict(graph=dashboard.graph_data(rag, retrieval),
                passages=[dashboard.passage_payload(p, retrieval, result) for p in retrieval["passages"]])


class GraphContractTests(unittest.TestCase):
    def setUp(self):
        self.rag, self.ret = fixture()

    def test_mixed_multi_edge_path_keeps_each_direction_and_provenance(self):
        before = copy.deepcopy(self.ret)
        result = dashboard.graph_data(self.rag, self.ret)
        steps = result["paths"][0]["edges"]
        self.assertEqual([(s["subject"], s["relation"], s["object"]) for s in steps],
                         [("A", "first", "B"), ("C", "second", "B")])
        self.assertEqual([(s["traversal_from"], s["traversal_to"]) for s in steps], [("A", "B"), ("B", "C")])
        self.assertEqual([(s["edge_key"], s["chunk_id"], s["pages"], s["evidence"]) for s in steps],
                         [(0, "c1", [1], "evidence one"), (7, "c2", [2], "evidence two")])
        self.assertEqual(steps[1]["edge_id"], "stored-id")
        self.assertEqual(self.ret, before)
        json.dumps(result, allow_nan=False)

    def test_forward_and_reverse_single_edge(self):
        for start, end in [("A", "B"), ("B", "A")]:
            with self.subTest(start=start):
                self.ret["facts"][0]["path_edges"] = [dict(subject="A", object="B", edge_key=0,
                                                          traversal_from=start, traversal_to=end)]
                step = dashboard.graph_data(self.rag, self.ret)["paths"][0]["edges"][0]
                self.assertEqual((step["subject"], step["object"]), ("A", "B"))
                self.assertEqual((step["traversal_from"], step["traversal_to"]), (start, end))

    def test_empty_edges_are_never_fabricated(self):
        self.ret["facts"][0]["path_edges"] = []
        result = dashboard.graph_data(self.rag, self.ret)
        self.assertEqual(result["edges"], [])
        self.assertEqual(result["paths"][0]["edges"], [])

    def test_missing_provenance_not_borrowed_from_fact(self):
        self.rag.G["A"]["B"][0].clear()
        step = dashboard.graph_data(self.rag, self.ret)["paths"][0]["edges"][0]
        self.assertTrue(step["graph_present"])
        for key in ("relation", "edge_id", "chunk_id", "pages", "evidence"):
            self.assertIsNone(step[key])

    def test_missing_edge_or_key_not_resolved_to_another_edge(self):
        for key in (99, None):
            with self.subTest(key=key):
                self.ret["facts"][0]["path_edges"] = [dict(subject="A", object="B", edge_key=key)]
                result = dashboard.graph_data(self.rag, self.ret)
                self.assertEqual(result["edges"], [])
                self.assertFalse(result["paths"][0]["edges"][0]["graph_present"])

    def test_parallel_edges_and_multiple_traversals_keep_identity(self):
        self.rag.G.add_edge("A", "B", key=1, relation="parallel")
        self.ret["facts"][0]["path_edges"].append(dict(subject="A", object="B", edge_key=1))
        reverse = copy.deepcopy(self.ret["facts"][0])
        reverse["path_edges"] = [dict(subject="A", object="B", edge_key=0, traversal_from="B", traversal_to="A")]
        self.ret["facts"].append(reverse)
        result = dashboard.graph_data(self.rag, self.ret)
        self.assertEqual(len(result["edges"]), 3)
        edge = next(e for e in result["edges"] if e["subject"] == "A" and e["edge_key"] == 0)
        self.assertEqual(edge["traversals"], [{"from": "A", "to": "B"}, {"from": "B", "to": "A"}])

    def test_overview_keeps_real_edge_key_and_source(self):
        raw = __import__("pickle").dumps(self.rag.G)
        with patch("pathlib.Path.open", unittest.mock.mock_open(read_data=raw)):
            result = dashboard.overview()
        self.assertEqual(len(result["edges"]), 2)
        self.assertEqual(result["edges"][1]["edge_key"], 7)
        self.assertEqual(result["edges"][1]["evidence"], "evidence two")
        self.assertIsNone(result["edges"][1]["traversal_from"])


class ScoreContractTests(unittest.TestCase):
    def setUp(self):
        _, self.ret = fixture()

    def payload(self, passage, claims=(), reranker=False):
        return dashboard.passage_payload(passage, self.ret, {"claims": list(claims)}, reranker)

    def test_cosine_and_quote_match_are_separate(self):
        result = self.payload(self.ret["passages"][0], [dict(chunk_id="c1", match=100, verdict="SUPPORTED")])
        self.assertEqual(result["retrieval_score"], 0.6)
        self.assertEqual(result["score_kind"], "cosine_similarity")
        self.assertEqual(result["quote_match"], 100)
        self.assertEqual(result["verification_verdict"], "SUPPORTED")
        self.assertTrue(result["verified"])

    def test_placeholder_zero_is_unknown_but_dense_zero_is_real(self):
        self.assertIsNone(self.payload(self.ret["passages"][1])["retrieval_score"])
        self.assertIsNone(self.payload(self.ret["passages"][1])["score_kind"])
        self.assertEqual(self.payload(self.ret["passages"][2])["retrieval_score"], 0.0)

    def test_reranker_and_null(self):
        p = dict(chunk_id="other", score=0.0, pages=[])
        self.assertEqual(self.payload(p, reranker=True)["score_kind"], "reranker_relevance")
        self.assertEqual(self.payload(p, reranker=True)["retrieval_score"], 0.0)
        for value in (None, float("nan"), float("inf"), True):
            p["score"] = value
            self.assertIsNone(self.payload(p, reranker=True)["retrieval_score"])

    def test_zero_match_and_missing_verdict(self):
        result = self.payload(self.ret["passages"][0], [dict(chunk_id="c1", match=0)])
        self.assertEqual(result["quote_match"], 0)
        self.assertIsNone(result["verification_verdict"])
        self.assertFalse(result["verified"])

    def test_missing_verification_is_not_zero(self):
        result = self.payload(self.ret["passages"][0])
        self.assertIsNone(result["quote_match"])
        self.assertIsNone(result["verification_verdict"])
        self.assertEqual(result["verifications"], [])

    def test_multiple_claims_keep_individual_matches(self):
        result = self.payload(self.ret["passages"][0], [dict(chunk_id="c1", match=90, verdict="SUPPORTED"),
                                                       dict(chunk_id="c1", match=100, verdict="SUPPORTED")])
        self.assertEqual(result["quote_match"], 90)
        self.assertEqual([v["quote_match"] for v in result["verifications"]], [90, 100])

    def test_query_fixture_keeps_existing_retrieval_call_without_models(self):
        rag, ret = fixture()
        rag.retrieve = Mock(return_value=copy.deepcopy(ret))
        rag.answer = Mock(return_value=dict(answer="fixture", claims=[]))
        rag.embed = None
        with patch.object(dashboard, "engine", return_value=rag), \
             patch.object(dashboard, "release_memory"), patch.object(dashboard, "ensure_ollama"):
            result = dashboard.query({"question": "fixture", "sources": 6}, answer_requested=False)
        rag.retrieve.assert_called_once_with("fixture", k_final=6)
        rag.answer.assert_not_called()
        self.assertEqual(len(result["graph"]["paths"][0]["edges"]), 2)
        self.assertIsNone(result["passages"][1]["quote_match"])


if __name__ == "__main__":
    if "--fixture-json" in sys.argv:
        print(json.dumps(contract_fixture(), ensure_ascii=False, allow_nan=False))
    else:
        unittest.main()
