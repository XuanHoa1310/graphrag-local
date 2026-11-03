"""Independent correction tests: no pipeline, model, graph builder or Chroma calls."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import correction_layer as layer

FIXTURES = ROOT / "tests" / "fixtures" / "correction"
MANIFEST = ROOT / "corrections" / "approved-2026-11-03-r1.json"


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.raw = (FIXTURES / "triples.json").read_bytes()
        self.chunks = (FIXTURES / "chunks.json").read_bytes()
        self.records = json.loads(self.raw)
        self.manifest = json.loads(MANIFEST.read_bytes())
        self.manifest["inputs"] = dict(raw_triples_sha256=layer.sha256(self.raw),
                                       chunks_sha256=layer.sha256(self.chunks))

    def apply(self, manifest=None, raw=None, chunks=None):
        return layer.apply_corrections(self.raw if raw is None else raw,
            self.chunks if chunks is None else chunks,
            layer.canonical_bytes(self.manifest if manifest is None else manifest))

    def rebind_raw(self, records):
        self.raw = layer.canonical_bytes(records)
        self.manifest["inputs"]["raw_triples_sha256"] = layer.sha256(self.raw)

    def rebind_chunks(self, chunks):
        self.chunks = layer.canonical_bytes(chunks)
        self.manifest["inputs"]["chunks_sha256"] = layer.sha256(self.chunks)

    def test_fixture_signatures_match_pinned_approved_rules(self):
        self.assertEqual([layer.triple_signature(t) for t in self.records],
                         [r["signature"] for r in self.manifest["rules"]])
        self.assertTrue(layer.triple_signature(self.records[0]).endswith(
            "c995bcca94e76ce8121d6103a2ae80c90877fcab1db7e48e5c0e554e9c545e69"))

    def test_signature_ignores_key_order_and_non_identity_fields(self):
        record = dict(reversed(list(self.records[0].items())))
        record.update(evidence="changed evidence", pages=[999], diagnostic_position=123)
        self.assertEqual(layer.triple_signature(record), layer.triple_signature(self.records[0]))

    def test_each_of_six_identity_fields_changes_signature(self):
        for field in layer.SIGNATURE_FIELDS:
            record = dict(self.records[0])
            record[field] += " x"
            with self.subTest(field=field):
                self.assertNotEqual(layer.triple_signature(record), layer.triple_signature(self.records[0]))

    def test_signature_does_not_silently_normalize_text(self):
        record = dict(self.records[0], entity1=self.records[0]["entity1"] + " ")
        self.assertNotEqual(layer.triple_signature(record), layer.triple_signature(self.records[0]))

    def test_invalid_signature_fields_fail(self):
        for value in [None, 5, ""]:
            with self.subTest(value=value), self.assertRaises(layer.CorrectionError):
                layer.triple_signature(dict(self.records[0], entity1=value))

    def test_record_reordering_does_not_change_rule_targets(self):
        first = self.apply()
        self.rebind_raw(list(reversed(self.records)))
        second = self.apply()
        self.assertEqual(first["effective_triples"], second["effective_triples"])
        self.assertEqual(first["entity_attributes"], second["entity_attributes"])
        self.assertEqual(first["correction_audit"]["records"], second["correction_audit"]["records"])

    def test_quarantine_and_representation_removed_before_resolution(self):
        result = self.apply()
        self.assertEqual(result["effective_triples"], [self.records[0]])
        audit = result["correction_audit"]
        self.assertEqual(audit["counts"], dict(raw=6, effective=1, quarantine=3,
            represented_as_attribute=2, explicit_keep=1))
        quarantined = [r for r in audit["records"] if r["action"] == "quarantine"]
        self.assertEqual({r["signature"] for r in quarantined},
                         {layer.triple_signature(t) for t in self.records[3:]})
        self.assertEqual({layer.triple_signature(r["original"]) for r in audit["records"]},
                         {layer.triple_signature(t) for t in self.records})
        self.assertFalse(any(key in {"entity1_c", "entity2_c"}
                             for t in result["effective_triples"] for key in t))

    def test_birthday_record_is_unchanged(self):
        self.assertEqual(self.apply()["effective_triples"][0], self.records[0])

    def test_background_keeps_both_original_signatures_and_no_type_relabel(self):
        node = self.apply()["entity_attributes"]["nodes"][self.records[0]["entity1"]]
        background, = node["background"]
        self.assertEqual(background["value"], self.records[1]["entity2"])
        self.assertEqual(background["value_kind"], "family_background")
        self.assertEqual({s["signature"] for s in background["sources"]},
                         {layer.triple_signature(t) for t in self.records[1:3]})
        self.assertNotIn("type", background)
        self.assertTrue(all(t["entity2_type"] == self.records[1]["entity2_type"] for t in self.records[1:3]))

    def test_names_attach_only_to_existing_person_without_dates(self):
        attrs = self.apply()["entity_attributes"]["nodes"]
        self.assertEqual(list(attrs), [self.records[0]["entity1"]])
        names = attrs[self.records[0]["entity1"]]["names"]
        expected = [(n["value"], n["name_kind"]) for n in self.manifest["name_attributes"]]
        self.assertEqual([(n["value"], n["name_kind"]) for n in names], expected)
        self.assertTrue(all(set(n) == {"value", "name_kind", "sources"} for n in names))
        self.assertEqual({s["signature"] for n in names for s in n["sources"]},
                         {layer.triple_signature(self.records[0])})

    def test_every_attribute_source_has_exact_evidence_pages_and_lineage(self):
        result = self.apply()
        chunks = {c["chunk_id"]: c for c in json.loads(self.chunks)}
        records = {layer.triple_signature(t): t for t in self.records}
        for node in result["entity_attributes"]["nodes"].values():
            for values in node.values():
                for value in values:
                    for source in value["sources"]:
                        original = records[source["signature"]]
                        chunk = chunks[source["source_chunk_id"]]
                        self.assertEqual(source["evidence"], original["evidence"])
                        self.assertIn(source["evidence"], chunk["text"])
                        self.assertEqual(source["pages"], original["pages"])
                        self.assertEqual(source["evidence_sha256"], layer.sha256(source["evidence"].encode("utf-8")))
                        self.assertEqual(source["source_chunk_sha256"], layer.object_sha256(chunk))
                        self.assertEqual(source["correction_revision"], self.manifest["revision"])

    def test_unmatched_facts_are_preserved(self):
        unrelated = dict(self.records[0], relation="fixture relation")
        self.rebind_raw(self.records + [unrelated])
        self.assertEqual(self.apply()["effective_triples"], [self.records[0], unrelated])

    def test_raw_file_hash_drift_fails_even_if_only_whitespace_changes(self):
        with self.assertRaisesRegex(layer.CorrectionError, "raw_triples file SHA-256"):
            self.apply(raw=self.raw + b" ")

    def test_chunks_file_hash_drift_fails(self):
        with self.assertRaisesRegex(layer.CorrectionError, "chunks file SHA-256"):
            self.apply(chunks=self.chunks + b" ")

    def test_per_chunk_hash_catches_drift_after_global_hash_is_rebound(self):
        chunks = json.loads(self.chunks)
        chunks[0]["text"] += " changed"
        self.rebind_chunks(chunks)
        with self.assertRaisesRegex(layer.CorrectionError, "chunk hash mismatch"):
            self.apply()

    def test_evidence_hash_drift_fails(self):
        self.manifest["rules"][0]["evidence_sha256"] = "0" * 64
        with self.assertRaisesRegex(layer.CorrectionError, "evidence hash mismatch"):
            self.apply()

    def test_original_evidence_drift_fails(self):
        records = copy.deepcopy(self.records)
        records[0]["evidence"] += " changed"
        self.rebind_raw(records)
        with self.assertRaisesRegex(layer.CorrectionError, "original record mismatch"):
            self.apply()

    def test_missing_source_chunk_fails(self):
        self.rebind_chunks([])
        with self.assertRaisesRegex(layer.CorrectionError, "source chunk missing"):
            self.apply()

    def test_evidence_must_be_literal_even_if_all_hashes_are_rebound(self):
        chunks = json.loads(self.chunks)
        chunk = next(c for c in chunks if c["chunk_id"] == self.records[0]["source_chunk_id"])
        chunk["text"] = "no evidence here"
        self.rebind_chunks(chunks)
        for rule in self.manifest["rules"]:
            if rule["original"]["source_chunk_id"] == chunk["chunk_id"]:
                rule["source_chunk_sha256"] = layer.object_sha256(chunk)
        with self.assertRaisesRegex(layer.CorrectionError, "not verbatim"):
            self.apply()

    def test_page_mismatch_fails(self):
        chunks = json.loads(self.chunks)
        chunk = next(c for c in chunks if c["chunk_id"] == self.records[0]["source_chunk_id"])
        chunk["pages"] = [999]
        self.rebind_chunks(chunks)
        for rule in self.manifest["rules"]:
            if rule["original"]["source_chunk_id"] == chunk["chunk_id"]:
                rule["source_chunk_sha256"] = layer.object_sha256(chunk)
        with self.assertRaisesRegex(layer.CorrectionError, "pages mismatch"):
            self.apply()

    def test_duplicate_count_requires_explicit_approval(self):
        self.rebind_raw(self.records + [copy.deepcopy(self.records[3])])
        with self.assertRaisesRegex(layer.CorrectionError, "multiplicity mismatch"):
            self.apply()
        self.manifest["rules"][3]["expected_count"] = 2
        result = self.apply()
        self.assertEqual(result["correction_audit"]["counts"]["quarantine"], 4)
        self.assertEqual(result["effective_triples"], [self.records[0]])

    def test_duplicate_representation_keeps_source_multiplicity(self):
        self.rebind_raw(self.records + [copy.deepcopy(self.records[1])])
        self.manifest["rules"][1]["expected_count"] = 2
        result = self.apply()
        sources = result["entity_attributes"]["nodes"][self.records[0]["entity1"]]["background"][0]["sources"]
        self.assertEqual(len(sources), 2)
        self.assertEqual(sum(s["source_record_count"] for s in sources), 3)

    def test_missing_target_is_not_silently_skipped(self):
        self.rebind_raw(self.records[1:])
        with self.assertRaisesRegex(layer.CorrectionError, "multiplicity mismatch"):
            self.apply()

    def test_duplicate_rule_is_rejected(self):
        self.manifest["rules"].append(copy.deepcopy(self.manifest["rules"][0]))
        with self.assertRaisesRegex(layer.CorrectionError, "duplicate rule"):
            self.apply()

    def test_unknown_action_or_type_patch_is_rejected(self):
        self.manifest["rules"][1]["action"] = "patch_type"
        with self.assertRaisesRegex(layer.CorrectionError, "unsupported correction action"):
            self.apply()

    def test_unapproved_manifest_or_broader_scope_is_rejected(self):
        for field, value in [("status", "proposed"), ("scope", "publish")]:
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                manifest["approval"][field] = value
                with self.assertRaises(layer.CorrectionError):
                    self.apply(manifest=manifest)

    def test_resolved_input_is_rejected(self):
        records = copy.deepcopy(self.records)
        records[0]["entity1_c"] = records[0]["entity1"]
        self.rebind_raw(records)
        with self.assertRaisesRegex(layer.CorrectionError, "pre-resolution only"):
            self.apply()

    def test_names_cannot_use_quarantined_source_or_invented_value(self):
        for change in [dict(source_signature=self.manifest["rules"][3]["signature"]),
                       dict(value="Invented name")]:
            manifest = copy.deepcopy(self.manifest)
            manifest["name_attributes"][0].update(change)
            with self.subTest(change=change), self.assertRaises(layer.CorrectionError):
                self.apply(manifest=manifest)

    def test_attribute_cannot_create_new_subject(self):
        self.manifest["rules"][1]["attribute"]["node"] = "New person"
        with self.assertRaisesRegex(layer.CorrectionError, "preserve the original subject"):
            self.apply()

    def test_idempotence_does_not_mutate_sources_or_previous_result(self):
        original = (self.raw, self.chunks, copy.deepcopy(self.manifest))
        first, second = self.apply(), self.apply()
        self.assertEqual(layer.canonical_bytes(first), layer.canonical_bytes(second))
        first["effective_triples"][0]["relation"] = "mutated result"
        self.assertEqual(second, self.apply())
        self.assertEqual(original, (self.raw, self.chunks, self.manifest))

    def test_corrected_output_is_not_accepted_as_raw(self):
        with self.assertRaisesRegex(layer.CorrectionError, "raw_triples file SHA-256"):
            self.apply(raw=layer.canonical_bytes(self.apply()["effective_triples"]))

    def test_duplicate_json_keys_fail_closed(self):
        with self.assertRaisesRegex(layer.CorrectionError, "duplicate JSON key"):
            layer.apply_corrections(self.raw, self.chunks, b'{"schema_version":1,"schema_version":1}')

    def test_no_pipeline_imports_or_build_calls(self):
        import ast
        tree = ast.parse((ROOT / "correction_layer.py").read_text(encoding="utf-8"))
        forbidden = {"pipeline_common", "graphrag_core", "chromadb", "torch", "networkx"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertFalse(any(alias.name.split(".")[0] in forbidden for alias in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or "").split(".")[0], forbidden)

    def test_sandbox_output_is_idempotent_and_never_overwrites(self):
        layer.SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=layer.SANDBOX_ROOT) as temporary:
            out = Path(temporary) / "result"
            result = self.apply()
            layer.write_sandbox_outputs(out, result)
            before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
            layer.write_sandbox_outputs(out, self.apply())
            self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()})
            result["effective_triples"] = []
            with self.assertRaisesRegex(layer.CorrectionError, "refusing to overwrite"):
                layer.write_sandbox_outputs(out, result)
            self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()})

    def test_live_output_is_rejected_before_any_directory_write(self):
        with patch.object(Path, "mkdir", side_effect=AssertionError("unexpected write")):
            for target in [ROOT / "workspace" / "graph_bfs", layer.SANDBOX_ROOT,
                           layer.SANDBOX_ROOT / ".." / "escape"]:
                with self.subTest(target=target), self.assertRaises(layer.CorrectionError):
                    layer.write_sandbox_outputs(target, self.apply())

    def test_cli_failure_leaves_no_output(self):
        layer.SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=layer.SANDBOX_ROOT) as temporary:
            folder = Path(temporary)
            input_dir = folder / "input"
            input_dir.mkdir()
            (input_dir / "triples.json").write_bytes(self.raw + b" ")
            (input_dir / "chunks.json").write_bytes(self.chunks)
            manifest_path = folder / "manifest.json"
            manifest_path.write_bytes(layer.canonical_bytes(self.manifest))
            out = folder / "result"
            process = subprocess.run([sys.executable, "-B", str(ROOT / "correction_layer.py"),
                "--input-dir", str(input_dir), "--manifest", str(manifest_path), "--output-dir", str(out)],
                capture_output=True, text=True, encoding="utf-8", check=False)
            self.assertEqual(process.returncode, 2)
            self.assertIn("source drift", process.stderr)
            self.assertFalse(out.exists())

    def test_writer_rejects_extra_output_names_before_writing(self):
        layer.SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=layer.SANDBOX_ROOT) as temporary:
            out = Path(temporary) / "result"
            result = self.apply()
            result["../unexpected"] = {}
            with self.assertRaisesRegex(layer.CorrectionError, "correction result"):
                layer.write_sandbox_outputs(out, result)
            self.assertFalse(out.exists())

    def test_malformed_action_and_name_fields_fail_with_correction_error(self):
        for field in ("action", "name_kind", "source_signature"):
            manifest = copy.deepcopy(self.manifest)
            target = manifest["rules"][0] if field == "action" else manifest["name_attributes"][0]
            target[field] = []
            with self.subTest(field=field), self.assertRaises(layer.CorrectionError):
                self.apply(manifest=manifest)

    def test_duplicate_source_chunk_ids_fail(self):
        chunks = json.loads(self.chunks)
        self.rebind_chunks(chunks + [chunks[0]])
        with self.assertRaisesRegex(layer.CorrectionError, "duplicate source chunk ID"):
            self.apply()

    def test_schema_is_local_and_documents_all_actions(self):
        schema = json.loads((ROOT / "corrections" / "manifest.schema.json").read_bytes())
        self.assertEqual(set(schema["$defs"]["rule"]["properties"]["action"]["enum"]), layer.ACTIONS)
        layer.validate_manifest(json.loads(MANIFEST.read_bytes()))


if __name__ == "__main__":
    unittest.main()
