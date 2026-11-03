"""Trusted model policy, separate from candidate observations. Never loads a model."""
import json
import re
from pathlib import Path

from correction_layer import canonical_bytes, require, sha256

BASELINE_PATH = Path(__file__).resolve().parent / "safety" / "embedding_baseline.json"
SEMANTIC_FIELDS = ("model_id", "model_revision", "tokenizer_id", "tokenizer_revision",
                   "tokenizer_config", "pooling", "dimension", "normalize", "encode",
                   "max_seq_length", "prompts", "default_prompt_name", "truncate_dim", "device", "dtype", "packages")


def require_baseline():
    value = json.loads(BASELINE_PATH.read_bytes())
    require(value.get("schema_version") == 1 and value.get("status") == "APPROVED",
            "NOT_VERIFIED: independent embedding baseline has not been approved")
    require(bool(value.get("approval_id")) and bool(value.get("evidence")), "NOT_VERIFIED: baseline evidence missing")
    expected = value.get("expected", {})
    require(set(expected) == set(SEMANTIC_FIELDS), "NOT_VERIFIED: baseline field inventory incomplete")
    for key in ("model_revision", "tokenizer_revision"):
        require(re.fullmatch(r"[0-9a-f]{40}", expected.get(key) or ""), "NOT_VERIFIED: baseline commit missing")
    for key in ("model_id", "tokenizer_id", "tokenizer_config", "pooling", "encode", "packages", "device", "dtype"):
        require(bool(expected.get(key)), f"NOT_VERIFIED: baseline {key} missing")
    require(type(expected.get("dimension")) is int and expected["dimension"] > 0 and expected.get("normalize") is True,
            "NOT_VERIFIED: baseline dimension/normalization missing")
    require(type(expected.get("max_seq_length")) is int and expected["max_seq_length"] > 0,
            "NOT_VERIFIED: baseline max sequence length missing")
    return value


def snapshot_baseline(root):
    from revision_pipeline import revision_file
    trusted = require_baseline()
    snapshot = json.loads(revision_file(root, "inputs/embedding_baseline.json").read_bytes())
    require(snapshot == trusted, "embedding baseline snapshot/trust-anchor drift")
    return trusted


def match_baseline(observed, baseline, config):
    expected = baseline["expected"]
    require(expected["model_id"] == config["embedding_model"], "baseline/config model mismatch")
    for key in SEMANTIC_FIELDS:
        require(key in observed and observed[key] == expected[key], f"embedding baseline mismatch: {key}")
    return sha256(canonical_bytes(baseline))


def check_candidate(root, observed, config):
    digest = match_baseline(observed, snapshot_baseline(root), config)
    require(observed.get("baseline_sha256") == digest, "fingerprint missing trusted baseline binding")
    return digest


def runtime_model_config(root, config):
    baseline = snapshot_baseline(root)
    from revision_pipeline import revision_file
    return dict(config, _revision_cache=str(revision_file(root, "cache/hf/hub")),
                _model_revision=baseline["expected"]["model_revision"],
                _tokenizer_revision=baseline["expected"]["tokenizer_revision"])


def check_runtime(root, model):
    from revision_pipeline import revision_file
    from revision_safety import fingerprint, check_fingerprint
    config = json.loads(revision_file(root, "inputs/config.json").read_bytes())
    indexed = json.loads(revision_file(root, "embedding_fingerprint.json").read_bytes())
    check_fingerprint(indexed, config, root)
    digest = check_candidate(root, indexed, config)
    actual = fingerprint(model, config, root)
    match_baseline(actual, snapshot_baseline(root), config)
    for key in SEMANTIC_FIELDS:
        require(actual.get(key) == indexed.get(key), f"runtime/index fingerprint mismatch: {key}")
    require(actual["config_files"] == indexed["config_files"], "runtime/index local model configuration mismatch")
    return digest
