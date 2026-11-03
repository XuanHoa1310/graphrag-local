"""Pure fixtures only: no builder, real model, Ollama or database client."""
import ast
import copy
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import correction_layer as correction
import revision_pipeline as revision
import revision_safety as safety
import graphrag_core as core
from test_revision_integration import correction_fixture


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(embedding_model="fixture", embedding_batch_size=4)
        import model_policy
        self.baseline = dict(schema_version=1, status="APPROVED", approval_id="FIXTURE-ONLY",
                             evidence=["synthetic unit fixture, not model evidence"],
                             expected={key: self.fp().get(key) for key in model_policy.SEMANTIC_FIELDS})
        baseline_patch = patch.object(model_policy, "require_baseline", return_value=self.baseline)
        baseline_patch.start()
        self.addCleanup(baseline_patch.stop)

    def fp(self):
        return dict(schema_version=1, model_id="fixture", model_revision="a" * 40,
                    model_revision_verified=True, tokenizer_id="fixture-tokenizer",
                    tokenizer_revision="b" * 40, tokenizer_revision_verified=True,
                    tokenizer_config={"model_max_length": 512}, max_seq_length=512,
                    prompts={}, default_prompt_name=None, truncate_dim=None,
                    pooling=[dict(config={})], dimension=2, normalize=True,
                    encode=dict(batch_size=4, normalize_embeddings=True, show_progress_bar=False),
                    device="cpu", dtype="torch.float32", packages=safety.package_versions(),
                    config_files={"cache/config.json": "a" * 64})

    def collection(self):
        expected = {"id": ("document", {"revision": "r1"})}
        rows = dict(ids=["id"], documents=["document"], metadatas=[{"revision": "r1"}], embeddings=[[1., 0.]])
        client = types.SimpleNamespace(metadata={"revision": "r1"}, count=lambda: 1,
                                       get=Mock(return_value=rows))
        return client, expected, rows

    def graph_fixture(self, revision_name=None):
        raw_data, chunk_data, manifest_data = correction_fixture()
        manifest = json.loads(manifest_data)
        if revision_name:
            manifest["revision"] = revision_name
        result = correction.apply_corrections(raw_data, chunk_data, correction.canonical_bytes(manifest))
        raw = result["effective_triples"][0]
        a, b = raw["entity1"], raw["entity2"]
        canonical = {a: a, b: b}
        resolved = [dict(raw, raw_signature=correction.triple_signature(raw), entity1_c=a, entity2_c=b)]
        import networkx as nx
        graph = nx.MultiDiGraph(revision=result["entity_attributes"]["revision"])
        for node, side in ((a, "entity1"), (b, "entity2")):
            graph.add_node(node, type=raw[side + "_type"], mentions={raw["source_chunk_id"]: 1},
                           contexts=[raw["evidence"]], aliases=[])
        import re
        graph.add_edge(a, b, relation=raw["relation"], predicate=re.sub(r"\s+", "_", core.fold(raw["relation"])),
                       source_chunk=raw["source_chunk_id"], evidence=raw["evidence"], pages=raw["pages"], kind="extracted")
        from entity_attributes import attach_attributes
        attach_attributes(graph, result["entity_attributes"], canonical, graph.graph["revision"])
        return graph, resolved, result["effective_triples"], canonical, result["entity_attributes"], graph.graph["revision"], core

    def test_default_index_does_not_stop_or_call_ollama(self):
        import build_index
        common = types.ModuleType("pipeline_common")
        common.release_memory, common.memory_report, common.stop_ollama_model = Mock(), Mock(), Mock()
        with patch.dict(sys.modules, {"pipeline_common": common}):
            build_index.prepare_model({})
        common.stop_ollama_model.assert_not_called()
        tree = ast.parse((ROOT / "build_index.py").read_text())
        self.assertNotIn("stop_ollama_model", ast.dump(tree))

    def test_stop_helper_requires_explicit_request_without_importing_runtime(self):
        tree = ast.parse((ROOT / "pipeline_common.py").read_text(encoding="utf-8"))
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stop_ollama_model")
        namespace = {"CONFIG": {}, "shutil": Mock(), "subprocess": Mock()}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "fixture", "exec"), namespace)
        with self.assertRaisesRegex(RuntimeError, "explicit user request"):
            namespace["stop_ollama_model"]({})
        namespace["subprocess"].run.assert_not_called()

    def test_all_cache_paths_are_inside_root_and_offline(self):
        env = safety.cache_environment(self.root)
        for key in safety.ENV_PATHS:
            self.assertTrue(Path(env[key]).is_relative_to(self.root))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertFalse((self.root / "cache").exists())

    def test_write_escape_and_network_process_side_effects_rejected(self):
        guard = safety.write_guard(self.root)
        guard("open", (str(self.root / "inside"), "w", os.O_WRONLY))
        guard("open", (str(self.root.parent / "read-only"), "r", 0))
        for event, args in [("open", (str(self.root.parent / "outside"), "w", os.O_WRONLY)),
                            ("os.mkdir", (str(self.root.parent / "outside"),)),
                            ("os.rename", (str(self.root / "inside"), str(self.root.parent / "outside"))),
                            ("socket.connect", ()), ("subprocess.Popen", ())]:
            with self.subTest(event=event), self.assertRaises(correction.CorrectionError):
                guard(event, args)

    def test_missing_or_changed_fingerprint_fails(self):
        safety.check_fingerprint(self.fp(), self.config)
        for key, value in [("model_revision", None), ("tokenizer_revision_verified", False),
                           ("model_id", "other"), ("dimension", None), ("encode", {}),
                           ("pooling", []), ("config_files", {}), ("packages", {})]:
            fp = self.fp()
            fp[key] = value
            with self.subTest(key=key), self.assertRaises(correction.CorrectionError):
                safety.check_fingerprint(fp, self.config)

    def test_config_hash_drift_fails(self):
        fp = self.fp()
        fp["baseline_sha256"] = correction.sha256(correction.canonical_bytes(self.baseline))
        (self.root / "cache").mkdir()
        (self.root / "cache/config.json").write_text("{}")
        with self.assertRaisesRegex(correction.CorrectionError, "configuration drift"):
            safety.check_fingerprint(fp, self.config, self.root)

    def test_fingerprint_unknown_revision_is_not_claimed_verified(self):
        first = types.SimpleNamespace(auto_model=types.SimpleNamespace(config=types.SimpleNamespace()))
        class FakeModel:
            tokenizer = types.SimpleNamespace(name_or_path="local", init_kwargs={})
            max_seq_length, device, dtype = 512, "cpu", "float32"
            def __getitem__(self, index): return first
            def named_children(self): return []
            def get_sentence_embedding_dimension(self): return 2
        fp = safety.fingerprint(FakeModel(), self.config, self.root)
        self.assertIsNone(fp["model_revision"])
        self.assertFalse(fp["model_revision_verified"])
        with self.assertRaises(correction.CorrectionError):
            safety.check_fingerprint(fp, self.config)

    def test_vector_fixture_passes_without_chroma(self):
        col, expected, _ = self.collection()
        safety.validate_vectors(col, expected, "r1", 2)
        self.assertNotIn("chromadb", sys.modules)

    def test_missing_nonfinite_wrong_dimension_or_unnormalized_vector_fails(self):
        for vector in (None, [1.], [math.nan, 0.], [math.inf, 0.], [2., 0.]):
            col, expected, rows = self.collection()
            rows["embeddings"] = None if vector is None else [vector]
            with self.subTest(vector=vector), self.assertRaises(correction.CorrectionError):
                safety.validate_vectors(col, expected, "r1", 2)

    def test_vector_ids_documents_metadata_and_revision_are_exact(self):
        for key, value in [("ids", ["other"]), ("documents", ["other"]),
                           ("metadatas", [None]), ("metadatas", [{"revision": "r2"}])]:
            col, expected, rows = self.collection()
            rows[key] = value
            with self.subTest(key=key), self.assertRaises(correction.CorrectionError):
                safety.validate_vectors(col, expected, "r1", 2)
        col, expected, _ = self.collection()
        col.metadata["revision"] = "r2"
        with self.assertRaises(correction.CorrectionError):
            safety.validate_vectors(col, expected, "r1", 2)

    def test_graph_metadata_is_recomputed_without_builder(self):
        args = self.graph_fixture()
        with patch.object(core, "build_graph", side_effect=AssertionError("builder forbidden")):
            safety.validate_graph(*args)
        node = next(iter(args[0]))
        args[0].nodes[node]["mentions"]["quarantined-source"] = 1
        with self.assertRaisesRegex(correction.CorrectionError, "metadata"):
            safety.validate_graph(*args)

    def test_missing_attribute_or_edge_provenance_and_mixed_graph_revision_fail(self):
        for change in ("attribute", "edge", "revision"):
            args = self.graph_fixture()
            graph = args[0]
            if change == "attribute":
                del graph.nodes[next(iter(graph))]["names"][0]["sources"]
            elif change == "edge":
                next(iter(graph.edges(data=True)))[2].pop("evidence")
            else:
                graph.graph["revision"] = "other"
            with self.subTest(change=change), self.assertRaises(correction.CorrectionError):
                safety.validate_graph(*args)

    def test_ready_rejected_without_acceptance_even_with_stages(self):
        state = dict(stages={stage: {} for stage in revision.STAGES})
        with patch.object(revision, "build_root", return_value=self.root), \
             patch.object(revision, "verify_revision", return_value=state), \
             patch.object(revision, "_state_write") as write:
            with self.assertRaisesRegex(correction.CorrectionError, "has not run"):
                revision.seal_revision(self.root)
        write.assert_not_called()

    def test_acceptance_evidence_must_match_revision_and_input_hashes(self):
        state = dict(stages={}, inputs={"input": "hash"}, code_sha256={})
        for result in ({}, dict(schema_version=1, revision=self.root.name, passed=True,
                               stages={}, inputs={"input": "changed"}, code_sha256={})): 
            (self.root / "acceptance.json").write_text(json.dumps(result))
            with self.assertRaises(correction.CorrectionError):
                safety.check_acceptance(self.root, state)

    def acceptance_fixture(self):
        import pickle
        args = self.graph_fixture(self.root.name)
        graph, resolved, effective, canonical, attributes, rev, _ = args
        raw, chunks_bytes, manifest_bytes = correction_fixture()
        manifest = json.loads(manifest_bytes)
        manifest["revision"] = rev
        chunks = json.loads(chunks_bytes)
        result = correction.apply_corrections(raw, chunks_bytes, correction.canonical_bytes(manifest))
        hierarchy = {}
        for level, cid, parent in ((0, "root", None), (1, "l1", "root"), (2, "l2", "l1")):
            hierarchy[cid] = dict(id=cid, level=level, parent=parent, nodes=list(graph), revision=rev)
        for node in graph:
            graph.nodes[node].update(community_l1="l1", community_l2="l2", community_id="l2")
        evidence = effective[0]["evidence"]
        chunk_id = effective[0]["source_chunk_id"]
        pages = core.page_label(effective[0]["pages"])
        reports, report_chunks, meta = {}, {}, {}
        for cid, h in hierarchy.items():
            rid = cid + "::part::0"
            reports[rid] = f"Community {cid}; level={h['level']}; parent={h['parent']}\nEntities: " + "; ".join(graph) + f"\nEvidence:\n[{chunk_id}|{pages}] {evidence}"
            report_chunks[rid] = [chunk_id]
            meta[rid] = dict(community_id=cid, level=h["level"], parent=h["parent"] or "", part=0, revision=rev)
        fp = self.fp()
        fp["config_files"] = {"cache/config.json": correction.sha256(b"{}")}
        fp["baseline_sha256"] = correction.sha256(correction.canonical_bytes(self.baseline))
        payloads = {"inputs/embedding_baseline.json": self.baseline,
                    "inputs/triples.json": json.loads(raw), "inputs/chunks.json": chunks,
                    "inputs/correction_manifest.json": manifest, "inputs/config.json": self.config,
                    "inputs/canonical_map_baseline.json": canonical,
                    "inputs/build_context.json": dict(signature="fixture", pdf_sha256="fixture"),
                    "inputs/extraction_summary.json": {}, "intermediate/resolved_triples.json": resolved,
                    "intermediate/canonical_map.json": canonical, "embedding_fingerprint.json": fp}
        payloads.update({"corrections/" + key + ".json": value for key, value in result.items()})
        for prefix in ("intermediate/", "graph_bfs/"):
            payloads.update({prefix + name + ".json": value for name, value in
                (("hierarchy", hierarchy), ("community_reports", reports), ("report_chunks", report_chunks), ("report_meta", meta))})
        payloads["graph_bfs/chunks.json"] = chunks
        state = dict(stages={stage: {"revision": rev, "sha256": {}} for stage in revision.STAGES},
                     inputs={"inputs/config.json": correction.sha256(correction.canonical_bytes(self.config)),
                             "inputs/correction_manifest.json": correction.sha256(correction.canonical_bytes(manifest))},
                     code_sha256={})
        payloads["graph_bfs/build_info.json"] = dict(revision=rev, signature="fixture", pdf_sha256="fixture",
            correction_manifest_sha256=state["inputs"]["inputs/correction_manifest.json"])
        payloads["index_inventory.json"] = dict(revision=rev, config_sha256=state["inputs"]["inputs/config.json"],
            fingerprint_sha256=correction.sha256(correction.canonical_bytes(fp)), collections={name: dict(revision=rev, count=count)
            for name, count in zip(revision.COLLECTIONS, (len(chunks), len(graph), len(reports)))})
        for name, value in payloads.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(correction.canonical_bytes(value))
            if name not in state["inputs"]:
                state["stages"]["graph"]["sha256"][name] = correction.sha256(path.read_bytes())
        for name in ("intermediate/knowledge_graph_stage.gpickle", "intermediate/knowledge_graph_community.gpickle", "graph_bfs/knowledge_graph.gpickle"):
            (self.root / name).write_bytes(pickle.dumps(graph))
            state["stages"]["graph"]["sha256"][name] = correction.sha256((self.root / name).read_bytes())
        (self.root / "inputs/triples.json").write_bytes(raw)
        (self.root / "inputs/chunks.json").write_bytes(chunks_bytes)
        for name in revision.INPUT_FILES:
            state["inputs"][name] = correction.sha256((self.root / name).read_bytes())
            state["stages"]["graph"]["sha256"].pop(name, None)
        (self.root / "cache").mkdir()
        (self.root / "cache/config.json").write_bytes(b"{}")
        (self.root / "chroma_db").mkdir()
        (self.root / "chroma_db/fixture.dat").write_bytes(b"not a database")
        expected = {
            "chunks_bfs": {t["chunk_id"]: (t["text"], dict(revision=rev, doc_name=t["doc_name"], position=t["position"], pages=core.page_label(t["pages"]))) for t in chunks},
            "entities_bfs": {f"entity_{i}": (n, dict(revision=rev, type=graph.nodes[n]["type"], community_id="l2")) for i, n in enumerate(graph)},
            "reports_bfs": {f"report_{rid}": (text, dict(revision=rev, report_id=rid, community_id=meta[rid]["community_id"], level=meta[rid]["level"], parent=meta[rid]["parent"], part=0)) for rid, text in reports.items()}}
        cols = {}
        for name, rows in expected.items():
            values = dict(ids=list(rows), documents=[r[0] for r in rows.values()], metadatas=[r[1] for r in rows.values()], embeddings=[[1., 0.] for _ in rows])
            cols[name] = types.SimpleNamespace(metadata={"revision": rev}, count=Mock(return_value=len(rows)), get=Mock(return_value=values))
        client = types.SimpleNamespace(list_collections=lambda: list(cols), get_collection=lambda name: cols[name])
        return state, client, cols

    def test_complete_acceptance_fixture_and_seal_gate_without_any_builder(self):
        state, client, _ = self.acceptance_fixture()
        with patch.object(revision, "verify_revision", return_value=state), \
             patch.object(core, "build_graph", side_effect=AssertionError("builder forbidden")), \
             patch.object(core, "build_hierarchy", side_effect=AssertionError("builder forbidden")), \
             patch.object(core, "index_pipeline", side_effect=AssertionError("builder forbidden")):
            result = safety.acceptance(self.root, core, client)
        from candidate_session import content_inventory
        result["content_sha256"] = content_inventory(self.root, state)
        result["isolation"] = dict(exclusive=True, persistence_complete=True, backend="FIXTURE-ONLY")
        (self.root / "acceptance.json").write_bytes(correction.canonical_bytes(result))
        safety.check_acceptance(self.root, state)
        (self.root / "chroma_db/fixture.dat").write_bytes(b"drift")
        with self.assertRaisesRegex(correction.CorrectionError, "inventory changed"):
            safety.check_acceptance(self.root, state)

    def test_acceptance_rejects_missing_metadata_before_any_collection_read(self):
        state, client, cols = self.acceptance_fixture()
        (self.root / "graph_bfs/report_meta.json").write_text("{}")
        with patch.object(revision, "verify_revision", return_value=state), self.assertRaises(correction.CorrectionError):
            safety.acceptance(self.root, core, client)
        for col in cols.values():
            col.get.assert_not_called()

    def test_acceptance_rejects_missing_vectors(self):
        state, client, cols = self.acceptance_fixture()
        cols["entities_bfs"].get.return_value["embeddings"] = None
        with patch.object(revision, "verify_revision", return_value=state), self.assertRaisesRegex(correction.CorrectionError, "missing vector"):
            safety.acceptance(self.root, core, client)

    def test_acceptance_rejects_report_with_no_provenance_even_if_chunk_list_is_empty(self):
        state, client, _ = self.acceptance_fixture()
        for prefix in ("intermediate/", "graph_bfs/"):
            path = self.root / (prefix + "community_reports.json")
            reports = json.loads(path.read_bytes())
            first = next(iter(reports))
            reports[first] = "\n".join(reports[first].splitlines()[:3])
            path.write_text(json.dumps(reports), encoding="utf-8")
            path = self.root / (prefix + "report_chunks.json")
            chunks = json.loads(path.read_bytes())
            chunks[first] = []
            path.write_text(json.dumps(chunks), encoding="utf-8")
        with patch.object(revision, "verify_revision", return_value=state), self.assertRaisesRegex(correction.CorrectionError, "missing report provenance"):
            safety.acceptance(self.root, core, client)

    def test_hierarchy_mixed_revision_or_wrong_membership_fails(self):
        args = self.graph_fixture()
        graph = args[0]
        hierarchy = {"root": dict(id="root", level=0, parent=None, nodes=list(graph), revision="other")}
        with self.assertRaises(correction.CorrectionError):
            safety.validate_hierarchy(graph, hierarchy, args[-2])

    def test_seal_refuses_all_post_acceptance_changes_and_keeps_staging(self):
        import hashlib
        from candidate_session import content_inventory
        state, client, _ = self.acceptance_fixture()
        state["status"] = "staging"
        manifest = self.root / "revision.json"
        manifest.write_bytes(correction.canonical_bytes(state))
        with patch.object(revision, "verify_revision", return_value=state):
            result = safety.acceptance(self.root, core, client)
        result.update(content_sha256=content_inventory(self.root, state),
                      isolation=dict(exclusive=True, persistence_complete=True, backend="FIXTURE-ONLY"),
                      staging_manifest_sha256=correction.sha256(manifest.read_bytes()))
        (self.root / "acceptance.json").write_bytes(correction.canonical_bytes(result))
        cases = (("late.tmp", b"partial"), ("intermediate/orphan.json", b"{}"),
                 ("graph_bfs/community_reports.json", b"{}"), ("embedding_fingerprint.json", b"{}"),
                 ("revision.json", b"{}"), ("intermediate/resolved_triples.json", None))
        for name, replacement in cases:
            path = self.root / name
            old = path.read_bytes() if path.exists() else None
            if replacement is None:
                path.unlink()
            else:
                path.write_bytes(replacement)
            with self.subTest(path=name), patch.object(revision, "build_root", return_value=self.root), \
                 patch.object(revision, "verify_revision", return_value=state), \
                 patch.object(revision, "guarded_finalize") as finalize, patch.object(revision, "_state_write") as write:
                with self.assertRaises(correction.CorrectionError):
                    revision.seal_revision(self.root)
                finalize.assert_not_called()
                write.assert_not_called()
                self.assertEqual(state["status"], "staging")
            if old is None:
                path.unlink()
            else:
                path.write_bytes(old)


if __name__ == "__main__":
    unittest.main()
