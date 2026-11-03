"""Explicit, staged revision paths. No builder is run on import or by --help."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import argparse
import copy
import json
import pickle
import re
from pathlib import Path

from correction_layer import apply_corrections, canonical_bytes, require, sha256, triple_signature
from entity_attributes import attach_attributes, check_canonical_map

ROOT = Path(__file__).resolve().parent
STAGES = ("graph", "communities", "index", "overview")
COLLECTIONS = ("chunks_bfs", "entities_bfs", "reports_bfs")
INPUT_FILES = {"inputs/" + name + ".json" for name in (
    "triples", "chunks", "canonical_map_baseline", "build_context", "extraction_summary", "config", "correction_manifest", "embedding_baseline")}
CODE_FILES = ("correction_layer.py", "entity_attributes.py", "revision_pipeline.py", "revision_safety.py", "model_policy.py", "candidate_session.py", "safety/embedding_baseline.json", "graphrag_core.py",
              "build_graph.py", "build_communities.py", "build_index.py", "visualize_graph.py",
              "pipeline_common.py", "run_pipeline.py", "run.py", "ask.py", "dashboard.py", "dashboard/index.html")
DEPENDENCIES = {
    "graph": {"requires": ["inputs"], "outputs": [
        "corrections/effective_triples.json", "corrections/entity_attributes.json", "corrections/correction_audit.json",
        "intermediate/resolved_triples.json", "intermediate/canonical_map.json", "intermediate/merge_log.json",
        "intermediate/graph_report.json", "intermediate/kg_validation.json", "intermediate/knowledge_graph_stage.gpickle"]},
    "communities": {"requires": ["graph"], "outputs": [
        "intermediate/knowledge_graph_community.gpickle", "intermediate/hierarchy.json",
        "intermediate/community_reports.json", "intermediate/report_chunks.json", "intermediate/report_meta.json"]},
    "index": {"requires": ["communities"], "outputs": [
        "graph_bfs/knowledge_graph.gpickle", "graph_bfs/chunks.json", "graph_bfs/hierarchy.json",
        "graph_bfs/community_reports.json", "graph_bfs/report_chunks.json", "graph_bfs/report_meta.json",
        "graph_bfs/build_info.json", "index_inventory.json", "embedding_fingerprint.json"]},
    "overview": {"requires": ["index"], "outputs": ["graph_bfs/knowledge_graph_overview.html"]},
}


def build_root(value):
    candidate = Path(value)
    require(candidate.is_absolute(), "revision root must be absolute, never a live config fallback")
    require(not candidate.is_symlink() and not candidate.is_junction(), "revision root cannot be a symlink/junction")
    candidate = candidate.resolve()
    bases = (ROOT / "revisions", ROOT / "tests" / "revision_sandbox")
    require(any(candidate.parent == base for base in bases),
            "revision root must be a direct child of revisions or tests/revision_sandbox")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", candidate.name) is not None,
            "invalid revision directory name")
    return candidate


def revision_file(root, relative):
    candidate = (root / relative).resolve()
    require(candidate.is_relative_to(root) and candidate != root, "revision path escapes root")
    return candidate


def _read(root, relative):
    return json.loads(revision_file(root, relative).read_bytes())


def _write(root, relative, value, binary=False):
    path = revision_file(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(value if binary else canonical_bytes(value) + b"\n")


def _state_write(root, state):
    path = revision_file(root, "revision.json")
    temporary = revision_file(root, "revision.json.tmp")
    with temporary.open("xb") as stream:
        stream.write(canonical_bytes(state) + b"\n")
    temporary.replace(path)


def initialize_revision(root, source_root, manifest_path):
    """Future explicit preparation only; does not activate or build a release."""
    root, source_root = build_root(root), Path(source_root).resolve()
    require(not root.exists(), "revision already exists; refusing overwrite")
    require(not source_root.is_relative_to(root) and not root.is_relative_to(source_root),
            "source and revision roots must be disjoint")
    from model_policy import require_baseline, BASELINE_PATH
    require_baseline()
    source_files = {"inputs/embedding_baseline.json": BASELINE_PATH,
                    "inputs/triples.json": source_root / "intermediate/triples.json",
                    "inputs/chunks.json": source_root / "intermediate/chunks.json",
                    "inputs/canonical_map_baseline.json": source_root / "intermediate/canonical_map.json",
                    "inputs/build_context.json": source_root / "intermediate/build_context.json",
                    "inputs/extraction_summary.json": source_root / "intermediate/extraction_summary.json",
                    "inputs/config.json": ROOT / "config.json", "inputs/correction_manifest.json": Path(manifest_path)}
    payloads = {name: path.read_bytes() for name, path in source_files.items()}
    require(all(path.read_bytes() == payloads[name] for name, path in source_files.items()),
            "source changed during snapshot capture")
    manifest = json.loads(payloads["inputs/correction_manifest.json"])
    require(manifest["revision"] == root.name, "root name must equal correction revision")
    # Preconditions are checked while everything is still read-only.
    apply_corrections(payloads["inputs/triples.json"], payloads["inputs/chunks.json"],
                      payloads["inputs/correction_manifest.json"])
    state = dict(schema_version=1, revision=root.name, status="staging", source_root=str(source_root),
                 inputs={name: sha256(value) for name, value in payloads.items()},
                 code_sha256={name: sha256((ROOT / name).read_bytes()) for name in CODE_FILES},
                 dependencies=copy.deepcopy(DEPENDENCIES), stages={})
    root.mkdir(parents=True)
    for name, value in payloads.items():
        _write(root, name, value, binary=True)
    _state_write(root, state)
    verify_revision(root)
    return state


def verify_revision(root, ready=False, check_code=True):
    root = build_root(root)
    state = _read(root, "revision.json")
    require(state.get("schema_version") == 1 and state.get("revision") == root.name,
            "revision identity mismatch")
    require(state.get("dependencies") == DEPENDENCIES, "dependency manifest mismatch")
    require(state.get("status") == ("ready" if ready else "staging"), "revision is not in the required state")
    if ready:
        require(set(state["stages"]) == set(STAGES), "release stages incomplete")
    require(set(state["inputs"]) == INPUT_FILES, "input snapshot inventory mismatch")
    for relative, digest in state["inputs"].items():
        require(sha256(revision_file(root, relative).read_bytes()) == digest, f"input drift: {relative}")
    if check_code:
        require(set(state["code_sha256"]) == set(CODE_FILES), "code fingerprint inventory mismatch")
        for name, digest in state["code_sha256"].items():
            require(sha256((ROOT / name).read_bytes()) == digest, f"code drift: {name}")
    for stage, entry in state["stages"].items():
        require(stage in DEPENDENCIES and entry.get("revision") == root.name, "stage revision mismatch")
        require(set(entry["sha256"]) == set(DEPENDENCIES[stage]["outputs"]), "stage inventory mismatch")
        for relative, digest in entry["sha256"].items():
            require(sha256(revision_file(root, relative).read_bytes()) == digest, f"artifact drift: {relative}")
    if ready:
        from revision_safety import check_acceptance
        check_acceptance(root, state)
    return state


def stage_inputs(root, stage):
    root = build_root(root)
    state = verify_revision(root)
    require(stage in STAGES and stage not in state["stages"], "stage invalid or already completed")
    for dependency in DEPENDENCIES[stage]["requires"]:
        require(dependency == "inputs" or dependency in state["stages"], f"missing dependency: {dependency}")
    require(not any(revision_file(root, name).exists() for name in DEPENDENCIES[stage]["outputs"]),
            "partial stage output exists; use a clean reviewed revision root")
    return root, state, _read(root, "inputs/config.json")


def _complete(root, state, stage):
    verify_revision(root)
    state["stages"][stage] = dict(revision=root.name, sha256={relative: sha256(revision_file(root, relative).read_bytes())
        for relative in DEPENDENCIES[stage]["outputs"]})
    _state_write(root, state)


def graph_stage(root, core):
    root, state, config = stage_inputs(root, "graph")
    result = apply_corrections(revision_file(root, "inputs/triples.json").read_bytes(),
                               revision_file(root, "inputs/chunks.json").read_bytes(),
                               revision_file(root, "inputs/correction_manifest.json").read_bytes())
    # Only the effective list can reach resolution and all metadata accumulators.
    resolution_input = [dict(t, raw_signature=triple_signature(t)) for t in result["effective_triples"]]
    triples, canonical, merge_log = core.resolve_entities(resolution_input, fuzzy_threshold=int(config["fuzzy_threshold"]))
    effective_names = {t[field] for t in result["effective_triples"] for field in ("entity1", "entity2")}
    removed_names = {entry["original"][field] for entry in result["correction_audit"]["records"]
                     if entry["action"] != "keep" for field in ("entity1", "entity2")} - effective_names
    check_canonical_map(canonical, _read(root, "inputs/canonical_map_baseline.json"), removed_names)
    graph = core.build_graph(triples)
    attach_attributes(graph, result["entity_attributes"], canonical, root.name)
    validation = core.validate_knowledge_graph(graph, _read(root, "inputs/chunks.json"))
    outputs = {"corrections/" + name + ".json": value for name, value in result.items()}
    outputs.update({"intermediate/resolved_triples.json": triples, "intermediate/canonical_map.json": canonical,
                    "intermediate/merge_log.json": merge_log, "intermediate/kg_validation.json": validation,
                    "intermediate/graph_report.json": core.graph_report(graph)})
    for relative, value in outputs.items():
        _write(root, relative, value)
    _write(root, "intermediate/knowledge_graph_stage.gpickle", pickle.dumps(graph), binary=True)
    _complete(root, state, "graph")


def _graph(root, relative):
    graph = pickle.loads(revision_file(root, relative).read_bytes())
    require(graph.graph.get("revision") == root.name, "graph revision mismatch")
    return graph


def communities_stage(root, core):
    root, state, config = stage_inputs(root, "communities")
    graph = _graph(root, "intermediate/knowledge_graph_stage.gpickle")
    hierarchy = core.build_hierarchy(graph, min_subcommunity=int(config["min_subcommunity"]), seed=int(config["random_seed"]))
    for entry in hierarchy.values():
        entry["revision"] = root.name
    reports, report_chunks, report_meta = core.build_extractive_reports(graph, hierarchy, max_tokens=int(config["report_max_tokens"]))
    require(set(reports) == set(report_chunks) == set(report_meta), "report inventory mismatch")
    for entry in report_meta.values():
        entry["revision"] = root.name
    for name, value in dict(hierarchy=hierarchy, community_reports=reports, report_chunks=report_chunks, report_meta=report_meta).items():
        _write(root, "intermediate/" + name + ".json", value)
    _write(root, "intermediate/knowledge_graph_community.gpickle", pickle.dumps(graph), binary=True)
    _complete(root, state, "communities")


def check_revision_payload(revision, graph, hierarchy, report_meta):
    require(graph.graph.get("revision") == revision, "graph revision mismatch")
    require(all(entry.get("revision") == revision for entry in hierarchy.values()), "hierarchy revision mismatch")
    require(all(entry.get("revision") == revision for entry in report_meta.values()), "report metadata revision mismatch")


def check_collections(collections, revision, expected_counts):
    require(set(collections) == set(expected_counts) == set(COLLECTIONS), "collection inventory mismatch")
    for name, collection in collections.items():
        require((collection.metadata or {}).get("revision") == revision, f"index revision mismatch: {name}")
        require(collection.count() == expected_counts[name], f"index count mismatch: {name}")


def index_stage(root, core, load_embedding_model, before_model=None):
    root, state, config = stage_inputs(root, "index")
    from model_policy import snapshot_baseline, runtime_model_config, match_baseline
    approved_baseline = snapshot_baseline(root)
    require(not revision_file(root, "chroma_db").exists(), "index directory exists; refusing collection deletion")
    graph = _graph(root, "intermediate/knowledge_graph_community.gpickle")
    chunks, hierarchy, reports, report_chunks, report_meta = [_read(root, relative) for relative in (
        "inputs/chunks.json", "intermediate/hierarchy.json", "intermediate/community_reports.json",
        "intermediate/report_chunks.json", "intermediate/report_meta.json")]
    check_revision_payload(root.name, graph, hierarchy, report_meta)
    if before_model is not None:
        before_model(config)
    from revision_safety import fingerprint, check_fingerprint
    model_config = runtime_model_config(root, config)
    model = load_embedding_model(model_config)
    model_fingerprint = fingerprint(model, config, root)
    model_fingerprint["baseline_sha256"] = match_baseline(model_fingerprint, approved_baseline, config)
    model_fingerprint.update(model_revision_verified=True, tokenizer_revision_verified=True)
    _write(root, "embedding_fingerprint.json", model_fingerprint)
    check_fingerprint(model_fingerprint, config, root)
    collections = core.index_pipeline(str(root), chunks, graph, model, reports, report_meta,
                                     batch_size=int(config["embedding_batch_size"]), revision=root.name)
    expected = dict(zip(COLLECTIONS, (len(chunks), len(graph), len(reports))))
    check_collections(dict(zip(COLLECTIONS, collections)), root.name, expected)
    _write(root, "index_inventory.json", dict(revision=root.name, collections={name: dict(revision=root.name, count=count)
        for name, count in expected.items()}, embedding_model=config["embedding_model"],
        fingerprint_sha256=sha256(canonical_bytes(model_fingerprint)), config_sha256=state["inputs"]["inputs/config.json"]))
    context = _read(root, "inputs/build_context.json")
    core.save_pipeline_artifacts(str(root), graph, chunks, hierarchy, reports, report_chunks, report_meta,
        dict(revision=root.name, signature=context["signature"], pdf_sha256=context["pdf_sha256"],
             parse_status=_read(root, "inputs/extraction_summary.json")["statuses"], graph_report=core.graph_report(graph),
             core_patch=core.CORE_PATCH, correction_manifest_sha256=state["inputs"]["inputs/correction_manifest.json"]))
    _complete(root, state, "index")


def overview_stage(root, renderer):
    root, state, _ = stage_inputs(root, "overview")
    renderer(_graph(root, "intermediate/knowledge_graph_community.gpickle"),
             revision_file(root, "graph_bfs/knowledge_graph_overview.html"))
    _complete(root, state, "overview")


def seal_revision(root):
    """Mark a fully validated candidate ready, never change a live pointer."""
    root = build_root(root)
    state = verify_revision(root)
    require(set(state["stages"]) == set(STAGES), "cannot seal incomplete revision")
    from revision_safety import check_acceptance
    check_acceptance(root, state)
    guarded_finalize(root, ready=True)


def guarded_finalize(root, *, ready=False, _session_factory=None, _validator=None):
    """Revalidate and seal inside ONE verified OS session, never a cooperative lock."""
    from candidate_session import exclusive_candidate, finalization_evidence, content_inventory
    from model_policy import snapshot_baseline
    from revision_safety import acceptance
    root = build_root(root)
    state = verify_revision(root)
    require(set(state["stages"]) == set(STAGES), "finalization requires all stages")
    snapshot_baseline(root)
    factory = exclusive_candidate if _session_factory is None else _session_factory
    if _validator is None:
        import graphrag_core as core
        validator = lambda selected, client: acceptance(selected, core, client)
    else:
        validator = _validator
    with factory(root) as session:
        session.assert_exclusive()
        require(verify_revision(root) == state, "revision changed before finalization session")
        manifest_bytes = revision_file(root, "revision.json").read_bytes()
        result = finalization_evidence(root, state, session, validator)
        result["staging_manifest_sha256"] = sha256(manifest_bytes)
        require(revision_file(root, "revision.json").read_bytes() == manifest_bytes, "manifest changed during validation")
        require(verify_revision(root) == state, "revision changed during validation")
        session.assert_exclusive()
        session.assert_persistence_complete()
        require(content_inventory(root, state) == result["content_sha256"], "artifact drift immediately before seal")
        temporary = revision_file(root, "acceptance.json.tmp")
        with temporary.open("xb") as stream:
            stream.write(canonical_bytes(result) + b"\n")
        temporary.replace(revision_file(root, "acceptance.json"))
        if ready:
            # Session remains held across the final check AND the ready-state write.
            session.assert_exclusive()
            require(revision_file(root, "revision.json").read_bytes() == manifest_bytes, "manifest changed before seal")
            require(content_inventory(root, state) == result["content_sha256"], "artifact changed before seal")
            state["status"] = "ready"
            _state_write(root, state)
    return result


def selected_runtime_root(value):
    root = build_root(value)
    verify_revision(root, ready=True)
    return root


def runtime_config(root):
    return _read(selected_runtime_root(root), "inputs/config.json")


def stage_argument(stage, argv=None):
    parser = argparse.ArgumentParser(description=f"Staged {stage}; never defaults to live output")
    parser.add_argument("--revision-root", required=True)
    parser.add_argument("--execute-build", action="store_true")
    args = parser.parse_args(argv)
    require(args.execute_build, "build execution requires explicit --execute-build approval")
    return build_root(args.revision_root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "validate", "seal"))
    parser.add_argument("--revision-root", required=True)
    parser.add_argument("--source-root")
    parser.add_argument("--manifest")
    parser.add_argument("--execute-build", action="store_true")
    args = parser.parse_args(argv)
    require(args.execute_build, "preparation/sealing requires explicit --execute-build approval")
    if args.action == "init":
        require(args.source_root and args.manifest, "init requires explicit source-root and manifest")
        initialize_revision(args.revision_root, args.source_root, args.manifest)
    elif args.action == "validate":
        guarded_finalize(args.revision_root)
    else:
        seal_revision(args.revision_root)


if __name__ == "__main__":
    main()
