"""Synthetic policy/session tests only. No real revision, models or database."""
import ast
import contextlib
import copy
import io
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import model_policy as policy
import candidate_session as session_module
import revision_safety as safety
import revision_pipeline as revision
import correction_layer as correction
import run_pipeline


class AuditFixTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(embedding_model="fixture-model", embedding_batch_size=4)
        self.fp = dict(schema_version=1, model_id="fixture-model", model_revision="a" * 40,
            tokenizer_id="fixture-tokenizer", tokenizer_revision="b" * 40,
            model_revision_verified=True, tokenizer_revision_verified=True,
            tokenizer_config={"model_max_length": 512}, pooling=[dict(module="pool", config={"mean": True})],
            dimension=2, normalize=True, encode=dict(batch_size=4, normalize_embeddings=True, show_progress_bar=False),
            max_seq_length=512, prompts={}, default_prompt_name=None, truncate_dim=None,
            device="cpu", dtype="float32", packages=safety.package_versions(),
            config_files={"cache/config.json": correction.sha256(b"{}")})
        self.baseline = dict(schema_version=1, status="APPROVED", approval_id="SYNTHETIC-TEST-ONLY",
            evidence=["not a model attestation"], expected={key: self.fp[key] for key in policy.SEMANTIC_FIELDS})
        self.fp["baseline_sha256"] = correction.sha256(correction.canonical_bytes(self.baseline))

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else correction.canonical_bytes(value))
        return path

    def model_fixture(self):
        self.write("inputs/config.json", self.config)
        self.write("inputs/embedding_baseline.json", self.baseline)
        self.write("embedding_fingerprint.json", self.fp)
        self.write("cache/config.json", b"{}")

    def test_real_baseline_remains_not_verified(self):
        self.assertEqual(json.loads(policy.BASELINE_PATH.read_bytes())["status"], "NOT_VERIFIED")
        with self.assertRaisesRegex(correction.CorrectionError, "NOT_VERIFIED"):
            policy.require_baseline()

    def test_baseline_changes_require_independent_approval_and_complete_values(self):
        path = self.write("external-baseline.json", self.baseline)
        with patch.object(policy, "BASELINE_PATH", path):
            self.assertEqual(policy.require_baseline(), self.baseline)
            for key in ("model_revision", "tokenizer_revision", "dimension", "pooling"):
                bad = copy.deepcopy(self.baseline)
                bad["expected"][key] = None
                path.write_bytes(correction.canonical_bytes(bad))
                with self.subTest(key=key), self.assertRaises(correction.CorrectionError):
                    policy.require_baseline()

    def test_new_valid_commit_pooling_dimension_tokenizer_or_encode_are_rejected(self):
        policy.match_baseline(self.fp, self.baseline, self.config)
        for key, value in (("model_revision", "c" * 40), ("tokenizer_revision", "d" * 40),
                           ("model_id", "other"), ("tokenizer_id", "other"), ("pooling", [{"config": {"mean": False}}]),
                           ("dimension", 3), ("normalize", False), ("encode", {}), ("tokenizer_config", {})):
            changed = copy.deepcopy(self.fp)
            changed[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(correction.CorrectionError, "baseline mismatch"):
                policy.match_baseline(changed, self.baseline, self.config)

    def test_index_refuses_unverified_baseline_before_model_or_builder(self):
        model, core = Mock(), Mock()
        with patch.object(revision, "stage_inputs", return_value=(self.root, {}, self.config)):
            with self.assertRaisesRegex(correction.CorrectionError, "NOT_VERIFIED"):
                revision.index_stage(self.root, core, model)
        model.assert_not_called()
        core.index_pipeline.assert_not_called()

    def test_candidate_snapshot_cannot_replace_trusted_baseline(self):
        self.model_fixture()
        changed = copy.deepcopy(self.baseline)
        changed["expected"]["model_revision"] = "e" * 40
        self.write("inputs/embedding_baseline.json", changed)
        with patch.object(policy, "require_baseline", return_value=self.baseline):
            with self.assertRaisesRegex(correction.CorrectionError, "trust-anchor drift"):
                policy.snapshot_baseline(self.root)

    def test_runtime_mismatch_is_checked_without_loading_model(self):
        self.model_fixture()
        actual = copy.deepcopy(self.fp)
        actual["pooling"] = [{"config": {"different": True}}]
        with patch.object(policy, "require_baseline", return_value=self.baseline), \
             patch.object(safety, "fingerprint", return_value=actual):
            with self.assertRaisesRegex(correction.CorrectionError, "pooling"):
                policy.check_runtime(self.root, object())
        self.assertNotIn("chromadb", sys.modules)

    def test_compatible_runtime_passes_with_synthetic_fingerprint(self):
        self.model_fixture()
        with patch.object(policy, "require_baseline", return_value=self.baseline), \
             patch.object(safety, "fingerprint", return_value=self.fp):
            policy.check_runtime(self.root, object())

    def test_fingerprint_observes_actual_tokenizer_settings_without_self_approval(self):
        auto = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path="fixture-model", _commit_hash="a" * 40))
        tokenizer = types.SimpleNamespace(name_or_path="fixture-tokenizer", init_kwargs={"_commit_hash": "b" * 40, "padding_side": "left"},
                                          model_max_length=512, padding_side="right", truncation_side="right", do_lower_case=False)
        class FakeModel:
            device, dtype, max_seq_length = "cpu", "float32", 512
            def __getitem__(self, index): return types.SimpleNamespace(auto_model=auto)
            def named_children(self): return []
            def get_sentence_embedding_dimension(self): return 2
        model = FakeModel()
        model.tokenizer = tokenizer
        observed = safety.fingerprint(model, self.config, self.root)
        self.assertEqual(observed["tokenizer_config"]["padding_side"], "right")
        self.assertFalse(observed["model_revision_verified"])
        self.assertFalse(observed["tokenizer_revision_verified"])

    def test_default_finalization_stops_without_opening_a_client_or_writing_ready(self):
        state = self.inventory_fixture()
        for stage in revision.STAGES:
            state["stages"].setdefault(stage, dict(sha256={}))
        validator = Mock()
        with patch.object(revision, "build_root", return_value=self.root), \
             patch.object(revision, "verify_revision", return_value=state), \
             patch.object(policy, "snapshot_baseline", return_value=self.baseline), \
             patch.object(revision, "_state_write") as write:
            with self.assertRaisesRegex(correction.CorrectionError, "NOT_VERIFIED"):
                revision.guarded_finalize(self.root, ready=True, _validator=validator)
        validator.assert_not_called()
        write.assert_not_called()

    def test_runtime_loader_blocks_before_chroma_open(self):
        import graphrag_core as core
        self.write("revision.json", {})
        fake = types.ModuleType("chromadb")
        fake.PersistentClient = Mock(side_effect=AssertionError("database forbidden"))
        with patch.object(revision, "selected_runtime_root", return_value=self.root), \
             patch.object(policy, "check_runtime", side_effect=correction.CorrectionError("mismatch")), \
             patch.dict(sys.modules, {"chromadb": fake}):
            with self.assertRaisesRegex(correction.CorrectionError, "mismatch"):
                core.load_pipeline_engine(str(self.root), object())
        fake.PersistentClient.assert_not_called()

    def extract(self, filename, name, namespace):
        tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[function], type_ignores=[]), filename, "exec"), namespace)
        return namespace[name]

    def test_ask_checks_compatibility_before_retrieval_or_ollama(self):
        rag = Mock()
        core = Mock()
        core.load_pipeline_engine.side_effect = correction.CorrectionError("runtime mismatch")
        namespace = dict(PROJECT_DIR=self.root, CONFIG=self.config, load_embedding_model=Mock(), core=core, ensure_ollama=Mock())
        ask = self.extract("ask.py", "ask", namespace)
        with patch.object(revision, "selected_runtime_root", return_value=self.root), \
             patch.object(revision, "runtime_config", return_value=self.config), \
             patch.object(policy, "runtime_model_config", return_value=self.config) as select:
            with self.assertRaisesRegex(correction.CorrectionError, "runtime mismatch"):
                ask("fixture", revision_root=str(self.root))
        select.assert_called_once()
        namespace["ensure_ollama"].assert_not_called()
        rag.retrieve.assert_not_called()

    def test_dashboard_model_guard_runs_before_engine_is_cached(self):
        self.write("revision.json", {})
        core = Mock()
        core.load_pipeline_engine.side_effect = correction.CorrectionError("runtime mismatch")
        namespace = dict(ENGINE=None, LOCK=threading.Lock(), PROJECT_DIR=self.root,
                         CONFIG=self.config, core=core, load_embedding_model=Mock())
        engine = self.extract("dashboard.py", "engine", namespace)
        with patch.object(policy, "runtime_model_config", return_value=self.config) as select:
            with self.assertRaisesRegex(correction.CorrectionError, "runtime mismatch"):
                engine()
        select.assert_called_once()
        self.assertIsNone(namespace["ENGINE"])

    def inventory_fixture(self):
        self.write("inputs/config.json", {})
        self.write("intermediate/output.json", {"fixture": True})
        self.write("revision.json", {"status": "staging"})
        return dict(status="staging", inputs={"inputs/config.json": "fixture"}, stages={
            "graph": dict(sha256={"intermediate/output.json": "fixture"})}, code_sha256={})

    def test_new_tmp_unregistered_modified_or_missing_file_are_detected(self):
        state = self.inventory_fixture()
        inventory = session_module.content_inventory(self.root, state)
        for name in ("intermediate/late.tmp", "intermediate/orphan.json"):
            path = self.write(name, {})
            with self.subTest(name=name), self.assertRaises(correction.CorrectionError):
                session_module.content_inventory(self.root, state)
            path.unlink()
        self.write("intermediate/output.json", {"modified": True})
        self.assertNotEqual(session_module.content_inventory(self.root, state), inventory)
        (self.root / "intermediate/output.json").unlink()
        with self.assertRaisesRegex(correction.CorrectionError, "missing"):
            session_module.content_inventory(self.root, state)

    def test_real_os_session_is_unavailable_not_a_fake_cooperative_lock(self):
        with self.assertRaisesRegex(correction.CorrectionError, "NOT_VERIFIED"):
            with session_module.exclusive_candidate(self.root):
                self.fail("must not enter")

    def fake_session(self):
        session = types.SimpleNamespace(assert_exclusive=Mock(), assert_persistence_complete=Mock(),
                                        readonly_client=Mock(), evidence=Mock())
        session.readonly_client.return_value = contextlib.nullcontext(object())
        session.evidence.return_value = dict(exclusive=True, persistence_complete=True, backend="SYNTHETIC-ONLY")
        return session

    def test_writer_during_validation_is_detected_and_client_scope_ends(self):
        state = self.inventory_fixture()
        session = self.fake_session()
        def changed(root, client):
            self.write("intermediate/output.json", {"changed": True})
            return {}
        with self.assertRaisesRegex(correction.CorrectionError, "during validation"):
            session_module.finalization_evidence(self.root, state, session, changed)
        session.assert_exclusive.assert_called()

    def test_unconfirmed_persistence_stops_before_validator(self):
        state = self.inventory_fixture()
        session, validator = self.fake_session(), Mock()
        session.assert_persistence_complete.side_effect = correction.CorrectionError("unflushed")
        with self.assertRaisesRegex(correction.CorrectionError, "unflushed"):
            session_module.finalization_evidence(self.root, state, session, validator)
        validator.assert_not_called()

    def test_hardlinks_and_reparse_paths_are_rejected(self):
        state = self.inventory_fixture()
        original = Path.stat
        def stat(path, *args, **kwargs):
            value = original(path, *args, **kwargs)
            if path.name == "output.json":
                fields = list(value)
                fields[3] = 2
                import os
                return os.stat_result(fields)
            return value
        with patch.object(Path, "stat", stat), self.assertRaisesRegex(correction.CorrectionError, "hardlink"):
            session_module.content_inventory(self.root, state)
        with patch.object(Path, "stat", stat), self.assertRaisesRegex(correction.CorrectionError, "hardlink"):
            safety.write_guard(self.root)("open", (str(self.root / "intermediate/output.json"), "w", 1))
        with patch.object(Path, "is_junction", return_value=True), self.assertRaisesRegex(correction.CorrectionError, "junction"):
            session_module.content_inventory(self.root, state)

    def test_candidate_root_link_is_refused_before_resolve(self):
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaisesRegex(correction.CorrectionError, "symlink"):
            revision.build_root(str(self.root))

    def test_finalization_holds_session_through_mocked_ready_write(self):
        state = self.inventory_fixture()
        for stage in revision.STAGES:
            state["stages"].setdefault(stage, dict(sha256={}))
        state["revision"] = self.root.name
        self.write("revision.json", state)
        held = {"active": False}
        session = self.fake_session()
        session.assert_exclusive.side_effect = lambda: self.assertTrue(held["active"])
        @contextlib.contextmanager
        def factory(root):
            held["active"] = True
            try:
                yield session
            finally:
                held["active"] = False
        validator = Mock(return_value=dict(passed=True, revision=self.root.name))
        def write(root, changed):
            self.assertTrue(held["active"])
            self.assertEqual(changed["status"], "ready")
            self.assertEqual(json.loads((root / "revision.json").read_bytes())["status"], "staging")
        with patch.object(revision, "build_root", return_value=self.root), \
             patch.object(revision, "verify_revision", return_value=state), \
             patch.object(policy, "snapshot_baseline", return_value=self.baseline), \
             patch.object(revision, "_state_write", side_effect=write) as save:
            revision.guarded_finalize(self.root, ready=True, _session_factory=factory, _validator=validator)
        save.assert_called_once()
        self.assertFalse(held["active"])
        # No real ready state was written: production backend is unavailable.
        self.assertEqual(json.loads((self.root / "revision.json").read_bytes())["status"], "staging")

    def test_revision_flags_cannot_run_legacy_but_legacy_without_flags_is_preserved(self):
        with patch.object(run_pipeline, "run_step") as step, patch("sys.stderr", new=io.StringIO()):
            for extra in (["--execute-build"], ["--mode", "revision"], ["--revision-root", str(self.root)]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    run_pipeline.main(["--from-step", "1", "--to-step", "4"] + extra)
            step.assert_not_called()
            run_pipeline.main(["--from-step", "1", "--to-step", "4"])
            self.assertEqual(step.call_count, 4)

    def test_revision_cli_requires_root_and_cli_ask_forwards_root(self):
        import run as wrapper
        with patch.object(wrapper, "pipeline_main") as build, patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                wrapper.main(["revision-build", "--execute-build"])
            build.assert_not_called()
        fake = types.ModuleType("ask")
        fake.ask = Mock(side_effect=correction.CorrectionError("runtime mismatch"))
        with patch.dict(sys.modules, {"ask": fake}), self.assertRaises(correction.CorrectionError):
            wrapper.main(["ask", "fixture", "--revision-root", str(self.root)])
        fake.ask.assert_called_once_with("fixture", revision_root=str(self.root))


if __name__ == "__main__":
    unittest.main()
