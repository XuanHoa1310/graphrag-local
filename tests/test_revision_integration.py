"""Fixture/mocked contracts only: never execute a graph/community/index builder."""
import ast
import copy
import importlib.util
import io
import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import correction_layer as correction
import entity_attributes as attributes
import revision_pipeline as revision
import graphrag_core as core
import run_pipeline

FIXTURE = ROOT / "tests/fixtures/correction"


def correction_fixture():
    raw = (FIXTURE / "triples.json").read_bytes()
    chunks = (FIXTURE / "chunks.json").read_bytes()
    manifest = json.loads((ROOT / "corrections/approved-2026-11-03-r1.json").read_bytes())
    manifest["inputs"] = dict(raw_triples_sha256=correction.sha256(raw), chunks_sha256=correction.sha256(chunks))
    return raw, chunks, correction.canonical_bytes(manifest)


def person_fixture():
    result = correction.apply_corrections(*correction_fixture())
    person = result["effective_triples"][0]["entity1"]
    birthday = result["effective_triples"][0]["entity2"]
    graph = nx.MultiDiGraph()
    graph.add_node(person, type="Nhân vật", mentions={"fixture": 1}, contexts=["original"], aliases=[])
    graph.add_node(birthday, type="Thời gian", mentions={"fixture": 1}, contexts=["original"], aliases=[])
    graph.add_edge(person, birthday, relation="sinh ngày", evidence="fixture edge evidence", source_chunk="fixture", pages=[50])
    return graph, result, person


class AttributeContractTests(unittest.TestCase):
    def test_attributes_do_not_add_edges_nodes_mentions_contexts_or_type_votes(self):
        graph, result, person = person_fixture()
        before_nodes, before_edges = set(graph), list(graph.edges(keys=True, data=True))
        before_data = copy.deepcopy(dict(graph.nodes(data=True)))
        attributes.attach_attributes(graph, result["entity_attributes"], {person: person}, result["entity_attributes"]["revision"])
        self.assertEqual(set(graph), before_nodes)
        self.assertEqual(list(graph.edges(keys=True, data=True)), before_edges)
        for node, data in before_data.items():
            for key in ("mentions", "contexts", "type"):
                self.assertEqual(graph.nodes[node][key], data[key])
        self.assertEqual(graph.nodes[person]["background"][0]["sources"],
                         result["entity_attributes"]["nodes"][person]["background"][0]["sources"])
        self.assertEqual(len(graph.nodes[person]["names"]), 2)
        self.assertEqual(graph.number_of_edges(), 1)
        self.assertFalse(any("Tri huyện" in node for node in graph))

    def test_attach_is_idempotent_and_does_not_mutate_sidecar(self):
        graph, result, person = person_fixture()
        original = copy.deepcopy(result["entity_attributes"])
        for _ in range(2):
            attributes.attach_attributes(graph, result["entity_attributes"], {person: person}, original["revision"])
        self.assertEqual(len(graph.nodes[person]["aliases"]), 2)
        self.assertEqual(original, result["entity_attributes"])

    def test_person_alias_cannot_migrate_to_father_or_new_node(self):
        for target in ("Nguyễn Sinh Sắc", "missing"):
            graph, result, person = person_fixture()
            graph.add_node("Nguyễn Sinh Sắc", type="Nhân vật")
            before = copy.deepcopy(dict(graph.nodes(data=True)))
            with self.subTest(target=target), self.assertRaises(correction.CorrectionError):
                attributes.attach_attributes(graph, result["entity_attributes"], {person: target}, result["entity_attributes"]["revision"])
            self.assertEqual(dict(graph.nodes(data=True)), before)

    def test_name_lookup_accented_unaccented_and_uppercase_no_models(self):
        graph, result, person = person_fixture()
        attributes.attach_attributes(graph, result["entity_attributes"], {person: person}, result["entity_attributes"]["revision"])
        engine = object.__new__(core.GraphRAG)
        engine.G = graph
        engine.node_fold = {node: core.fold(node) for node in graph}
        for name in graph.nodes[person]["names"]:
            for value in (name["value"], name["value"].upper(), core.strip_accents(name["value"])):
                with self.subTest(value=value):
                    self.assertIn(person, engine.link_entities(value + " là ai?"))
        self.assertNotIn(person, engine.link_entities("Nguyễn Sinh Sắc là ai?"))

    def test_entity_embedding_includes_attributes_and_exact_evidence(self):
        graph, result, person = person_fixture()
        attributes.attach_attributes(graph, result["entity_attributes"], {person: person}, result["entity_attributes"]["revision"])
        text = core.entity_embedding_text(graph, person)
        for property_name in ("names", "background"):
            for value in graph.nodes[person][property_name]:
                self.assertIn(value["value"], text)
                for source in value["sources"]:
                    self.assertIn(source["evidence"], text)
                    self.assertIn(source["source_chunk_id"], text)

    def test_legacy_embedding_text_is_unchanged_when_no_attributes(self):
        graph, _, person = person_fixture()
        expected = "\n".join([f"Entity: {person}", "Type: Nhân vật", "Aliases: ",
            f"Relations: {person} -- sinh ngày --> 19/5/1890", "Evidence: original"])
        self.assertEqual(core.entity_embedding_text(graph, person), expected)

    def test_report_input_contains_grounded_attributes_without_synthetic_edges(self):
        graph, result, person = person_fixture()
        attributes.attach_attributes(graph, result["entity_attributes"], {person: person}, result["entity_attributes"]["revision"])
        rows = list(attributes.report_evidence_rows(graph, {person}))
        birthday_evidence = result["effective_triples"][0]["evidence"]
        self.assertEqual(sum(evidence == birthday_evidence for _, _, evidence in rows), 1)
        self.assertEqual(list(attributes.report_evidence_rows(graph, set())), [])
        self.assertEqual(graph.number_of_edges(), 1)
        self.assertEqual(len(list(attributes.attribute_sources(graph, {person}))), 4)

    def test_canonical_guard_rejects_changed_added_and_unapproved_missing_keys(self):
        baseline = {"person": "person", "family": "family", "other": "other"}
        attributes.check_canonical_map({"person": "person", "other": "other"}, baseline, {"family"})
        for current in ({"person": "other", "other": "other"},
                        {"person": "person", "new": "new", "other": "other"}, {"person": "person"}):
            with self.subTest(current=current), self.assertRaises(correction.CorrectionError):
                attributes.check_canonical_map(current, baseline, {"family"})


class RevisionContractTests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / "tests/revision_sandbox"
        self.base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="fixture-", dir=self.base)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def state_fixture(self):
        inputs = {"inputs/config.json": correction.canonical_bytes({"fuzzy_threshold": 94})}
        inputs.update({name: b"{}" for name in revision.INPUT_FILES - set(inputs)})
        for relative, data in inputs.items():
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        state = dict(schema_version=1, revision=self.root.name, status="staging",
                     inputs={name: correction.sha256(data) for name, data in inputs.items()},
                     code_sha256={name: correction.sha256((ROOT / name).read_bytes()) for name in revision.CODE_FILES},
                     dependencies=copy.deepcopy(revision.DEPENDENCIES), stages={})
        (self.root / "revision.json").write_bytes(correction.canonical_bytes(state))
        return state

    def test_root_is_explicit_and_cannot_be_live_relative_or_nested_escape(self):
        self.assertEqual(revision.build_root(str(self.root)), self.root)
        for value in ("workspace", ROOT / "workspace", ROOT, self.base, self.root / "nested"):
            with self.subTest(value=value), self.assertRaises(correction.CorrectionError):
                revision.build_root(value)
        with self.assertRaises(correction.CorrectionError):
            revision.revision_file(self.root, "../escape")

    def test_revision_state_detects_input_and_code_drift(self):
        state = self.state_fixture()
        self.assertEqual(revision.verify_revision(self.root), state)
        (self.root / "inputs/config.json").write_bytes(b"{}")
        with self.assertRaisesRegex(correction.CorrectionError, "input drift"):
            revision.verify_revision(self.root)
        (self.root / "inputs/config.json").write_bytes(correction.canonical_bytes({"fuzzy_threshold": 94}))
        state["code_sha256"]["entity_attributes.py"] = "0" * 64
        (self.root / "revision.json").write_bytes(correction.canonical_bytes(state))
        with self.assertRaisesRegex(correction.CorrectionError, "code drift"):
            revision.verify_revision(self.root)

    def test_stage_refuses_missing_dependency_partial_output_and_completed_stage(self):
        self.state_fixture()
        with self.assertRaisesRegex(correction.CorrectionError, "missing dependency"):
            revision.stage_inputs(self.root, "communities")
        target = self.root / revision.DEPENDENCIES["graph"]["outputs"][0]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"fixture partial")
        with self.assertRaisesRegex(correction.CorrectionError, "partial stage"):
            revision.stage_inputs(self.root, "graph")

    def test_snapshot_inventory_cannot_silently_drop_a_required_input(self):
        state = self.state_fixture()
        state["inputs"].pop("inputs/triples.json")
        (self.root / "revision.json").write_bytes(correction.canonical_bytes(state))
        with self.assertRaisesRegex(correction.CorrectionError, "snapshot inventory"):
            revision.verify_revision(self.root)

    def test_incomplete_revision_cannot_be_loaded_or_sealed(self):
        self.state_fixture()
        with self.assertRaisesRegex(correction.CorrectionError, "required state"):
            revision.selected_runtime_root(self.root)
        with self.assertRaisesRegex(correction.CorrectionError, "cannot seal"):
            revision.seal_revision(self.root)

    def test_stage_hash_and_revision_mismatch_are_rejected(self):
        state = self.state_fixture()
        state["stages"]["graph"] = dict(revision="wrong", sha256={})
        (self.root / "revision.json").write_bytes(correction.canonical_bytes(state))
        with self.assertRaisesRegex(correction.CorrectionError, "stage revision mismatch"):
            revision.verify_revision(self.root)

    def test_graph_hierarchy_report_and_collection_revision_contract(self):
        graph = nx.MultiDiGraph()
        graph.graph["revision"] = "r1"
        hierarchy = {"c": dict(revision="r1")}
        reports = {"p": dict(revision="r1")}
        revision.check_revision_payload("r1", graph, hierarchy, reports)
        for data in (hierarchy, reports):
            key = next(iter(data))
            data[key]["revision"] = "r2"
            with self.assertRaises(correction.CorrectionError):
                revision.check_revision_payload("r1", graph, hierarchy, reports)
            data[key]["revision"] = "r1"
        collections = {name: types.SimpleNamespace(metadata={"revision": "r1"}, count=lambda: 1)
                       for name in revision.COLLECTIONS}
        counts = {name: 1 for name in revision.COLLECTIONS}
        revision.check_collections(collections, "r1", counts)
        collections["entities_bfs"].metadata["revision"] = "r2"
        with self.assertRaisesRegex(correction.CorrectionError, "index revision mismatch"):
            revision.check_collections(collections, "r1", counts)
        collections["entities_bfs"].metadata["revision"] = "r1"
        counts["chunks_bfs"] = 2
        with self.assertRaisesRegex(correction.CorrectionError, "index count mismatch"):
            revision.check_collections(collections, "r1", counts)

    def test_correction_filters_before_resolution_and_never_reaches_builder(self):
        raw, chunks, manifest = correction_fixture()
        for relative, data in {"inputs/triples.json": raw, "inputs/chunks.json": chunks,
                               "inputs/correction_manifest.json": manifest}.items():
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        fake_core = types.SimpleNamespace(resolve_entities=Mock(side_effect=RuntimeError("STOP at resolution boundary")),
                                          build_graph=Mock(side_effect=AssertionError("actual builder forbidden")))
        with patch.object(revision, "stage_inputs", return_value=(self.root, {}, {"fuzzy_threshold": 94})), \
             patch.object(revision, "_write", side_effect=AssertionError("no artifact writes")):
            with self.assertRaisesRegex(RuntimeError, "STOP at resolution"):
                revision.graph_stage(self.root, fake_core)
        records = fake_core.resolve_entities.call_args.args[0]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["relation"], "sinh ngày")
        self.assertIn("raw_signature", records[0])
        self.assertNotIn("raw_signature", json.loads(raw)[0])
        fake_core.build_graph.assert_not_called()

    def test_stage_arguments_need_both_explicit_root_and_execution_flag(self):
        with self.assertRaises(correction.CorrectionError):
            revision.stage_argument("graph", ["--revision-root", str(self.root)])
        self.assertEqual(revision.stage_argument("graph", ["--revision-root", str(self.root), "--execute-build"]), self.root)

    def test_index_path_guards_run_before_model_or_chroma_access(self):
        self.state_fixture()
        fake_core, model = Mock(), Mock(side_effect=AssertionError("model must not load"))
        with self.assertRaisesRegex(correction.CorrectionError, "missing dependency"):
            revision.index_stage(self.root, fake_core, model)
        model.assert_not_called()
        fake_core.index_pipeline.assert_not_called()
        self.assertNotIn("chromadb", sys.modules)

    def test_build_entrypoints_only_forward_revision_to_mocked_stages(self):
        for filename, function in (("build_graph.py", "graph_stage"), ("build_communities.py", "communities_stage"),
                                   ("build_index.py", "index_stage")):
            spec = importlib.util.spec_from_file_location("fixture_" + filename[:-3], ROOT / filename)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            common = types.ModuleType("pipeline_common")
            common.core, common.load_embedding_model = Mock(), Mock()
            with patch.object(module, function) as stage, patch.dict(sys.modules, {"pipeline_common": common}), \
                 patch("revision_safety.prepare_environment") as environment:
                module.main(["--revision-root", str(self.root), "--execute-build"])
                self.assertEqual(stage.call_args.args[0], self.root)
                environment.assert_called_once_with(self.root)
                common.load_embedding_model.assert_not_called()

    def test_runtime_loader_rejects_incomplete_revision_before_chroma(self):
        self.state_fixture()
        fake_chroma = types.ModuleType("chromadb")
        fake_chroma.PersistentClient = Mock(side_effect=AssertionError("must not open ChromaDB"))
        with patch.dict(sys.modules, {"chromadb": fake_chroma}):
            with self.assertRaisesRegex(correction.CorrectionError, "required state"):
                core.load_pipeline_engine(str(self.root), Mock())
        fake_chroma.PersistentClient.assert_not_called()

    def test_pipeline_refuses_legacy_full_build_before_any_subprocess(self):
        with patch.object(run_pipeline.subprocess, "run") as process, patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                run_pipeline.main([])
            with self.assertRaises(SystemExit):
                run_pipeline.main(["--from-step", "1", "--to-step", "4", "--revision-root", str(self.root)])
            process.assert_not_called()

    def test_pipeline_forwards_same_root_and_execute_flag_to_mock_subprocess(self):
        with patch.object(run_pipeline.subprocess, "run") as process, patch("sys.stdout", new=io.StringIO()):
            run_pipeline.run_step(5, self.root)
        command = process.call_args.args[0]
        self.assertEqual(command[-3:], ["--revision-root", str(self.root), "--execute-build"])

    def test_run_wrapper_cannot_bypass_pipeline_root_validation(self):
        import run as wrapper
        with patch.object(wrapper, "pipeline_main") as execute:
            wrapper.main(["build", "--from-step", "5", "--to-step", "8",
                          "--revision-root", str(self.root), "--execute-build"])
        self.assertEqual(execute.call_args.args[0][-3:], ["--revision-root", str(self.root), "--execute-build"])

    def test_core_index_code_has_no_collection_delete(self):
        tree = ast.parse((ROOT / "graphrag_core.py").read_text(encoding="utf-8"))
        index = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "index_pipeline")
        calls = [n.func.attr for n in ast.walk(index) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertNotIn("delete_collection", calls)
        self.assertIn("create_collection", calls)


if __name__ == "__main__":
    unittest.main()
