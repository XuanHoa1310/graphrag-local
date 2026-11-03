"""Isolated, fail-closed corrections before resolution; never imports the pipeline."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SANDBOX_ROOT = ROOT / "tests" / "correction_sandbox"
SIGNATURE_FIELDS = ("entity1", "entity1_type", "relation", "entity2", "entity2_type", "source_chunk_id")
RECORD_FIELDS = set(SIGNATURE_FIELDS) | {"evidence", "pages"}
ACTIONS = {"keep", "quarantine", "represent_as_attribute"}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
SIGNATURE = re.compile(r"triple-v1:[0-9a-f]{64}\Z")


class CorrectionError(ValueError):
    """A precondition failed; no correction output should be published."""


def require(condition, message):
    if not condition:
        raise CorrectionError(message)


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def object_sha256(value):
    return sha256(canonical_bytes(value))


def triple_signature(record):
    require(isinstance(record, dict), "record must be an object")
    require(all(isinstance(record.get(k), str) and record[k] for k in SIGNATURE_FIELDS),
            "signature requires six non-empty string fields")
    return "triple-v1:" + object_sha256({k: record[k] for k in SIGNATURE_FIELDS})


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load(data, label):
    try:
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_object,
                          parse_constant=lambda value: (_ for _ in ()).throw(
                              CorrectionError(f"invalid JSON constant: {value}")))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CorrectionError(f"invalid {label}: {exc}") from exc


def _keys(value, fields, label):
    require(isinstance(value, dict) and set(value) == set(fields),
            f"{label}: expected fields {sorted(fields)}")


def _text(value, label):
    require(isinstance(value, str) and bool(value.strip()), f"{label}: non-empty string required")


def _digest(value, label):
    require(isinstance(value, str) and SHA256.fullmatch(value) is not None,
            f"{label}: lowercase SHA-256 required")


def _record(value, label):
    _keys(value, RECORD_FIELDS, label)
    triple_signature(value)
    _text(value["evidence"], label + ".evidence")
    require(isinstance(value["pages"], list) and all(type(p) is int and p > 0 for p in value["pages"]),
            label + ".pages: positive integer list required")


def validate_manifest(manifest):
    """Validate the v1 schema without adding a runtime dependency."""
    _keys(manifest, {"schema_version", "revision", "approval", "inputs", "rules", "name_attributes"}, "manifest")
    require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
            "unsupported schema_version")
    _text(manifest["revision"], "revision")
    _keys(manifest["approval"], {"status", "scope", "source_report"}, "approval")
    require(manifest["approval"]["status"] == "approved", "manifest is not approved")
    require(manifest["approval"]["scope"] == "isolated_correction_layer_only", "unsupported approval scope")
    _text(manifest["approval"]["source_report"], "source_report")
    _keys(manifest["inputs"], {"raw_triples_sha256", "chunks_sha256"}, "inputs")
    for key, value in manifest["inputs"].items():
        _digest(value, key)
    require(isinstance(manifest["rules"], list) and bool(manifest["rules"]), "rules must be non-empty")
    seen = set()
    for rule in manifest["rules"]:
        require(isinstance(rule, dict) and isinstance(rule.get("action"), str)
                and rule["action"] in ACTIONS, "unsupported correction action")
        fields = {"signature", "expected_count", "original", "evidence_sha256", "source_chunk_sha256", "action", "reason"}
        if rule["action"] == "represent_as_attribute":
            fields.add("attribute")
        _keys(rule, fields, "rule")
        require(isinstance(rule["signature"], str) and SIGNATURE.fullmatch(rule["signature"]) is not None,
                "invalid triple signature")
        require(rule["signature"] not in seen, "duplicate rule signature")
        seen.add(rule["signature"])
        require(type(rule["expected_count"]) is int and rule["expected_count"] > 0,
                "expected_count must be a positive integer")
        _record(rule["original"], "original")
        require(triple_signature(rule["original"]) == rule["signature"], "original signature mismatch")
        _digest(rule["evidence_sha256"], "evidence_sha256")
        _digest(rule["source_chunk_sha256"], "source_chunk_sha256")
        _text(rule["reason"], "reason")
        if "attribute" in rule:
            attr = rule["attribute"]
            _keys(attr, {"node", "property", "value", "value_kind"}, "attribute")
            require(attr["property"] == "background", "unsupported attribute property")
            for key in ("node", "value", "value_kind"):
                _text(attr[key], key)
            require(attr["node"] == rule["original"]["entity1"] and attr["value"] == rule["original"]["entity2"],
                    "attribute must preserve the original subject and value")
    require(isinstance(manifest["name_attributes"], list), "name_attributes must be a list")
    seen_names = set()
    for name in manifest["name_attributes"]:
        _keys(name, {"node", "value", "name_kind", "source_signature"}, "name_attribute")
        for key in ("node", "value"):
            _text(name[key], key)
        require(isinstance(name["name_kind"], str)
                and name["name_kind"] in {"childhood_name", "subsequent_name"}, "unsupported name_kind")
        require(isinstance(name["source_signature"], str) and name["source_signature"] in seen,
                "name source rule missing")
        key = (name["node"], name["value"], name["name_kind"])
        require(key not in seen_names, "duplicate name attribute")
        seen_names.add(key)


def apply_corrections(raw_bytes, chunks_bytes, manifest_bytes):
    """Return new data only. Raw records are never mutated or passed to resolution."""
    manifest = _load(manifest_bytes, "manifest")
    validate_manifest(manifest)
    for label, data in (("raw_triples", raw_bytes), ("chunks", chunks_bytes)):
        require(sha256(data) == manifest["inputs"][label + "_sha256"],
                f"source drift: {label} file SHA-256 mismatch")
    raw, chunks = _load(raw_bytes, "raw triples"), _load(chunks_bytes, "chunks")
    require(isinstance(raw, list) and isinstance(chunks, list), "raw triples and chunks must be lists")
    by_signature = defaultdict(list)
    for record in raw:
        _record(record, "raw record (pre-resolution only)")
        by_signature[triple_signature(record)].append(record)
    lookup = {}
    for chunk in chunks:
        require(isinstance(chunk, dict) and isinstance(chunk.get("chunk_id"), str)
                and isinstance(chunk.get("text"), str) and isinstance(chunk.get("pages"), list),
                "invalid source chunk")
        require(chunk["chunk_id"] not in lookup, "duplicate source chunk ID")
        lookup[chunk["chunk_id"]] = chunk
    rules = {rule["signature"]: rule for rule in manifest["rules"]}
    sources = {}
    # Validate every precondition before deriving any corrected output.
    for signature, rule in rules.items():
        matches = by_signature[signature]
        require(len(matches) == rule["expected_count"],
                f"multiplicity mismatch: {signature}; expected {rule['expected_count']}, found {len(matches)}")
        require(all(record == rule["original"] for record in matches),
                f"source drift: original record mismatch for {signature}")
        original = rule["original"]
        chunk = lookup.get(original["source_chunk_id"])
        require(chunk is not None, f"source chunk missing: {original['source_chunk_id']}")
        require(object_sha256(chunk) == rule["source_chunk_sha256"],
                f"source drift: chunk hash mismatch for {signature}")
        require(sha256(original["evidence"].encode("utf-8")) == rule["evidence_sha256"],
                f"source drift: evidence hash mismatch for {signature}")
        require(original["evidence"] in chunk["text"], f"evidence is not verbatim in source chunk: {signature}")
        require(original["pages"] == chunk["pages"], f"source pages mismatch: {signature}")
        sources[signature] = dict(signature=signature, source_chunk_id=chunk["chunk_id"],
                                  pages=copy.deepcopy(original["pages"]), evidence=original["evidence"],
                                  evidence_sha256=rule["evidence_sha256"], source_chunk_sha256=rule["source_chunk_sha256"],
                                  source_record_count=rule["expected_count"], correction_revision=manifest["revision"])
    effective = [copy.deepcopy(record) for record in raw
                 if rules.get(triple_signature(record), {}).get("action", "keep") == "keep"]
    surviving_nodes = {record[field] for record in effective for field in ("entity1", "entity2")}
    nodes = {}

    def attach(node, property_name, value, source):
        require(node in surviving_nodes, "attribute target must already exist in effective triples")
        values = nodes.setdefault(node, {}).setdefault(property_name, [])
        entry = next((item for item in values if all(item.get(k) == v for k, v in value.items())), None)
        if entry is None:
            entry = dict(value, sources=[])
            values.append(entry)
        if source not in entry["sources"]:
            entry["sources"].append(copy.deepcopy(source))

    for signature, rule in sorted(rules.items()):
        if rule["action"] == "represent_as_attribute":
            attr = rule["attribute"]
            attach(attr["node"], attr["property"], {"value": attr["value"], "value_kind": attr["value_kind"]}, sources[signature])
    for name in manifest["name_attributes"]:
        signature = name["source_signature"]
        require(rules[signature]["action"] == "keep", "name source must be an explicitly kept record")
        require(name["node"] == rules[signature]["original"]["entity1"] and name["value"] in sources[signature]["evidence"],
                "name must be grounded in the approved subject evidence")
        attach(name["node"], "names", {"value": name["value"], "name_kind": name["name_kind"]}, sources[signature])
    counts = Counter()
    audit_records = []
    for signature, rule in sorted(rules.items()):
        counts[rule["action"]] += rule["expected_count"]
        audit_records.append(dict(signature=signature, action=rule["action"], reason=rule["reason"],
                                  matched_count=rule["expected_count"], original=copy.deepcopy(rule["original"]),
                                  source=copy.deepcopy(sources[signature])))
    lineage = dict(schema_version=1, revision=manifest["revision"], manifest_sha256=sha256(manifest_bytes),
                   inputs=copy.deepcopy(manifest["inputs"]))
    return dict(effective_triples=effective,
                entity_attributes=dict(schema_version=1, revision=manifest["revision"], nodes=nodes),
                correction_audit=dict(**lineage, records=audit_records,
                    counts=dict(raw=len(raw), effective=len(effective), quarantine=counts["quarantine"],
                                represented_as_attribute=counts["represent_as_attribute"], explicit_keep=counts["keep"])))


def sandbox_path(value):
    resolved = Path(value).resolve()
    require(resolved.is_relative_to(SANDBOX_ROOT) and resolved != SANDBOX_ROOT,
            "isolated mode requires a child directory under tests/correction_sandbox")
    return resolved


def write_sandbox_outputs(output_dir, result):
    """Never overwrite existing files; identical reruns are a no-op."""
    output_dir = sandbox_path(output_dir)
    _keys(result, {"effective_triples", "entity_attributes", "correction_audit"}, "correction result")
    payloads = {key + ".json": canonical_bytes(value) + b"\n" for key, value in result.items()}
    if output_dir.exists():
        require(output_dir.is_dir() and {p.name for p in output_dir.iterdir()} == set(payloads),
                "existing output directory does not match correction result")
        require(all(not (output_dir / name).is_symlink() and (output_dir / name).is_file()
                    and (output_dir / name).read_bytes() == value for name, value in payloads.items()),
                "existing correction outputs differ; refusing to overwrite")
        return
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Stage all three outputs together; failure leaves no partially written revision.
    with tempfile.TemporaryDirectory(prefix=".correction-stage-", dir=output_dir.parent) as temporary:
        stage = Path(temporary) / "outputs"
        stage.mkdir()
        for name, value in payloads.items():
            (stage / name).write_bytes(value)
        stage.rename(output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="sandbox copy containing triples.json and chunks.json")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True, help="new sandbox output directory")
    args = parser.parse_args(argv)
    try:
        input_dir, output_dir = sandbox_path(args.input_dir), sandbox_path(args.output_dir)
        require(not input_dir.is_relative_to(output_dir) and not output_dir.is_relative_to(input_dir),
                "input and output directories must be disjoint")
        raw_path, chunks_path = input_dir / "triples.json", input_dir / "chunks.json"
        require(raw_path.resolve().is_relative_to(input_dir) and chunks_path.resolve().is_relative_to(input_dir),
                "input files must not link outside the sandbox input directory")
        result = apply_corrections(raw_path.read_bytes(), chunks_path.read_bytes(), Path(args.manifest).read_bytes())
        write_sandbox_outputs(output_dir, result)
        print(json.dumps(result["correction_audit"]["counts"], sort_keys=True))
        return 0
    except (CorrectionError, OSError) as exc:
        parser.exit(2, f"correction failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
