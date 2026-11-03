"""Offline revision safety and acceptance checks; importing performs no I/O."""
from __future__ import annotations

import collections
import importlib.metadata
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

from correction_layer import apply_corrections, canonical_bytes, require, sha256, triple_signature

PACKAGES = ("sentence-transformers", "transformers", "huggingface-hub", "tokenizers",
            "torch", "chromadb", "tiktoken", "numpy", "networkx")
ENV_PATHS = {"HF_HOME": "cache/hf", "HF_HUB_CACHE": "cache/hf/hub",
             "HUGGINGFACE_HUB_CACHE": "cache/hf/hub", "HF_ASSETS_CACHE": "cache/hf/assets",
             "HUGGINGFACE_ASSETS_CACHE": "cache/hf/assets", "HF_XET_CACHE": "cache/hf/xet",
             "SENTENCE_TRANSFORMERS_HOME": "cache/hf/hub", "TRANSFORMERS_CACHE": "cache/hf/hub",
             "TIKTOKEN_CACHE_DIR": "cache/tiktoken", "DATA_GYM_CACHE_DIR": "cache/tiktoken",
             "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "cache/torch_extensions",
             "TRITON_CACHE_DIR": "cache/triton", "NUMBA_CACHE_DIR": "cache/numba",
             "XDG_CACHE_HOME": "cache/xdg", "TMP": "cache/tmp", "TEMP": "cache/tmp",
             "TMPDIR": "cache/tmp", "CUDA_CACHE_PATH": "cache/cuda"}


def inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    require(path.is_relative_to(root) and path != root, f"write path outside revision: {path}")
    return path


def writable_path(root, path):
    """Reject known link aliases BEFORE Python writes; not a race-proof OS lock."""
    original = Path(path)
    result = inside(root, original)
    for item in (original, *original.parents):
        if item == Path(root):
            break
        require(not item.is_symlink() and not item.is_junction(), "writable symlink/junction forbidden")
    if result.is_file():
        require(result.stat().st_nlink == 1, "writable hardlink forbidden")
    return result


def cache_environment(root):
    values = {key: str(inside(root, Path(root) / relative)) for key, relative in ENV_PATHS.items()}
    values.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  ANONYMIZED_TELEMETRY="False", PYTHONDONTWRITEBYTECODE="1")
    return values


def prepare_environment(root):
    """Builder process only. No external cache writes/downloads are approved."""
    from revision_pipeline import build_root, verify_revision
    root = build_root(root)
    verify_revision(root)
    # Imported libraries may have cached environment constants. Fail rather than guess.
    require(not any(name in sys.modules for name in ("huggingface_hub", "transformers",
                "sentence_transformers", "tiktoken", "torch", "chromadb")),
            "cache policy must be installed before model/tokenizer/torch/Chroma imports")
    values = cache_environment(root)
    values["GRAPHRAG_REVISION_ROOT"] = str(root)
    for key in ENV_PATHS:
        writable_path(root, values[key]).mkdir(parents=True, exist_ok=True)
    os.environ.update(values)
    tempfile.tempdir = values["TEMP"]
    sys.dont_write_bytecode = True
    sys.addaudithook(write_guard(root))
    return values


def write_guard(root):
    """Defense in depth for Python I/O; native DLL writes need an OS sandbox."""
    def guard(event, args):
        if event == "open":
            path, mode, flags = args
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing:
                if isinstance(path, int):
                    require(path in (1, 2), "unapproved writable file descriptor")
                else:
                    writable_path(root, path)
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime", "os.truncate"):
            writable_path(root, args[0])
        elif event in ("os.rename", "os.link", "os.symlink"):
            writable_path(root, args[0])
            writable_path(root, args[1])
        elif event in ("subprocess.Popen", "os.system", "socket.connect", "socket.bind"):
            require(False, f"revision build side effect forbidden: {event}")
    return guard


def package_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def file_inventory(folder):
    """Hash ordinary files; reject junction/symlink escape before reading."""
    folder = Path(folder).resolve()
    require(folder.is_dir(), f"missing directory: {folder}")
    result = {}
    for path in sorted(folder.rglob("*")):
        inside(folder, path)
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = sha256(path.read_bytes())
    require(bool(result), f"empty directory: {folder}")
    return result


def fingerprint(model, config, root):
    """Inspect an already loaded local model; never load or download one here."""
    first = model[0]
    auto = getattr(first, "auto_model", None)
    model_config = getattr(auto, "config", None)
    tokenizer = getattr(model, "tokenizer", None)
    token_options = getattr(tokenizer, "init_kwargs", {}) or {}
    model_commit = getattr(model_config, "_commit_hash", None)
    token_commit = token_options.get("_commit_hash")
    configs = {}
    cache = inside(root, Path(root) / "cache/hf/hub")
    if cache.exists():
        for path in sorted(cache.rglob("*")):
            inside(root, path)
            if path.is_file() and path.suffix == ".json":
                configs[path.relative_to(root).as_posix()] = sha256(path.read_bytes())
    pooling = []
    for name, module in model.named_children():
        getter = getattr(module, "get_config_dict", None)
        pooling.append({"module": name, "class": type(module).__module__ + "." + type(module).__name__,
                        "config": getter() if getter else None})
    return dict(schema_version=1, model_id=getattr(model_config, "_name_or_path", None), model_revision=model_commit,
                model_revision_verified=False,
                tokenizer_id=getattr(tokenizer, "name_or_path", None), tokenizer_revision=token_commit,
                tokenizer_revision_verified=False,
                tokenizer_config={key: getattr(tokenizer, key, None) for key in
                                  ("model_max_length", "padding_side", "truncation_side", "do_lower_case")},
                max_seq_length=getattr(model, "max_seq_length", None), pooling=pooling,
                prompts=getattr(model, "prompts", {}), default_prompt_name=getattr(model, "default_prompt_name", None),
                truncate_dim=getattr(model, "truncate_dim", None),
                report_tokenizer={"id": "cl100k_base", "fallback": "words-only-if-import-unavailable"},
                packages=package_versions(), dimension=model.get_sentence_embedding_dimension(),
                normalize=True, encode={"batch_size": int(config["embedding_batch_size"]),
                                        "normalize_embeddings": True, "show_progress_bar": False},
                device=str(model.device), dtype=str(model.dtype), config_files=configs)


def check_fingerprint(value, config, root=None):
    require(value.get("schema_version") == 1, "missing fingerprint schema")
    require(value.get("model_id") == config["embedding_model"], "fingerprint model mismatch")
    for key in ("model", "tokenizer"):
        require(value.get(key + "_revision_verified") is True and
                re.fullmatch(r"[0-9a-f]{40}", value.get(key + "_revision") or ""),
                f"unverified {key} revision")
    require(bool(value.get("tokenizer_id")) and bool(value.get("pooling")) and
            all(row.get("config") is not None for row in value["pooling"]), "missing tokenizer/pooling fingerprint")
    require(type(value.get("dimension")) is int and value["dimension"] > 0, "missing embedding dimension")
    require(value.get("normalize") is True and value.get("encode") == {
        "batch_size": int(config["embedding_batch_size"]), "normalize_embeddings": True,
        "show_progress_bar": False}, "fingerprint encode mismatch")
    require(bool(value.get("device")) and bool(value.get("dtype")), "missing device/dtype")
    require(value.get("packages") == package_versions() and all(value["packages"].values()),
            "fingerprint package mismatch or missing package")
    require(bool(value.get("config_files")), "missing local model configuration hashes")
    if root is not None:
        for name, digest in value["config_files"].items():
            path = inside(root, Path(root) / name)
            require(sha256(path.read_bytes()) == digest, "model configuration drift")


def validate_vectors(collection, expected, revision, dimension):
    """Read a supplied client in bounded pages; no database is opened here."""
    require((collection.metadata or {}).get("revision") == revision, "collection mixed revision")
    require(collection.count() == len(expected), "collection count mismatch")
    seen = set()
    for offset in range(0, len(expected), 128):
        rows = collection.get(limit=128, offset=offset, include=["documents", "metadatas", "embeddings"])
        ids = rows.get("ids")
        require(ids is not None and 0 < len(ids) <= 128, "missing collection IDs")
        require(all(rows.get(key) is not None and len(rows[key]) == len(ids)
                    for key in ("documents", "metadatas", "embeddings")), "missing vector/document/metadata")
        for ident, document, metadata, vector in zip(ids, rows["documents"], rows["metadatas"], rows["embeddings"]):
            require(ident in expected and ident not in seen, "unexpected/duplicate vector ID")
            require((document, metadata) == expected[ident], "vector document/metadata mismatch")
            require(vector is not None and len(vector) == dimension and
                    all(math.isfinite(float(x)) for x in vector), "missing/nonfinite/wrong dimension vector")
            require(abs(sum(float(x) ** 2 for x in vector) - 1.0) <= 0.01, "vector normalization mismatch")
            seen.add(ident)
    require(seen == set(expected), "missing vector IDs")


def validate_graph(graph, resolved, effective, canonical, attributes, revision, core):
    """Independent metadata accounting; does not invoke any builder."""
    require(graph.graph.get("revision") == revision, "graph mixed revision")
    require(len(resolved) == len(effective), "resolved multiplicity mismatch")
    for raw, record in zip(effective, resolved):
        require(all(record.get(k) == v for k, v in raw.items()) and
                record.get("raw_signature") == triple_signature(raw), "resolved raw/provenance mismatch")
        for field in ("entity1", "entity2"):
            require(record.get(field + "_c") == canonical.get(raw[field]), "resolved canonical mismatch")
    votes, mentions, aliases = (collections.defaultdict(collections.Counter) for _ in range(3))
    contexts, edges = collections.defaultdict(list), {}
    for t in resolved:
        a, b = t["entity1_c"], t["entity2_c"]
        if core.fold(a) == core.fold(b):
            continue
        for node, side in ((a, "entity1"), (b, "entity2")):
            votes[node][t[side + "_type"]] += 1
            mentions[node][t["source_chunk_id"]] += 1
            aliases[node][t[side]] += 1
            if t["evidence"] not in contexts[node]:
                contexts[node].append(t["evidence"])
        key = (a, b, core.relation_core(t["relation"]), t["source_chunk_id"])
        edges.setdefault(key, dict(relation=t["relation"], predicate=re.sub(r"\s+", "_", core.fold(t["relation"])),
                                   source_chunk=t["source_chunk_id"], evidence=t["evidence"], pages=t.get("pages", []), kind="extracted"))
    require(set(graph) == set(votes), "graph node inventory mismatch")
    actual = {}
    for a, b, data in graph.edges(data=True):
        key = (a, b, core.relation_core(data.get("relation", "")), data.get("source_chunk"))
        require(key not in actual, "duplicate graph edge")
        actual[key] = {k: data.get(k) for k in ("relation", "predicate", "source_chunk", "evidence", "pages", "kind")}
    require(actual == edges, "graph edge/provenance differs from effective triples")
    for node, data in graph.nodes(data=True):
        props = attributes["nodes"].get(node, {})
        expected_aliases = [n for n, _ in aliases[node].most_common() if core.fold(n) != core.fold(node)]
        for name in props.get("names", []):
            if name["value"] != node and name["value"] not in expected_aliases:
                expected_aliases.append(name["value"])
        require(data.get("type") == votes[node].most_common(1)[0][0] and
                data.get("mentions") == dict(mentions[node]) and data.get("contexts") == contexts[node][:8] and
                data.get("aliases") == expected_aliases, "graph metadata mismatch")
        for key in ("names", "background"):
            require(data.get(key, []) == props.get(key, []), "attribute provenance mismatch")


def acceptance(root, core, client):
    """Future explicit candidate validation. Caller supplies a candidate-only client."""
    import pickle
    from revision_pipeline import verify_revision, STAGES, COLLECTIONS, _read, revision_file
    from entity_attributes import check_canonical_map, report_evidence_rows
    state = verify_revision(root)
    require(set(state["stages"]) == set(STAGES), "acceptance requires all stages")
    load = lambda name: _read(root, name)
    result = apply_corrections(revision_file(root, "inputs/triples.json").read_bytes(),
        revision_file(root, "inputs/chunks.json").read_bytes(), revision_file(root, "inputs/correction_manifest.json").read_bytes())
    for key, value in result.items():
        require(load("corrections/" + key + ".json") == value, "correction audit/effective/attribute drift")
    effective, attributes = result["effective_triples"], result["entity_attributes"]
    canonical = load("intermediate/canonical_map.json")
    removed = {r["original"][field] for r in result["correction_audit"]["records"] if r["action"] != "keep"
               for field in ("entity1", "entity2")} - {t[field] for t in effective for field in ("entity1", "entity2")}
    check_canonical_map(canonical, load("inputs/canonical_map_baseline.json"), removed)
    resolved = load("intermediate/resolved_triples.json")
    graphs = [pickle.loads(revision_file(root, name).read_bytes()) for name in
              ("intermediate/knowledge_graph_stage.gpickle", "intermediate/knowledge_graph_community.gpickle", "graph_bfs/knowledge_graph.gpickle")]
    for graph in graphs:
        validate_graph(graph, resolved, effective, canonical, attributes, root.name, core)
        core.validate_knowledge_graph(graph, load("inputs/chunks.json"))
    graph = graphs[-1]
    for name in ("hierarchy", "community_reports", "report_chunks", "report_meta"):
        require(load("graph_bfs/" + name + ".json") == load("intermediate/" + name + ".json"), "snapshot report/hierarchy mismatch")
    hierarchy, reports, report_chunks, meta = [load("graph_bfs/" + name + ".json") for name in
                                            ("hierarchy", "community_reports", "report_chunks", "report_meta")]
    require(set(reports) == set(report_chunks) == set(meta) and bool(hierarchy), "report inventory missing")
    require({entry.get("community_id") for entry in meta.values()} == set(hierarchy), "missing community reports")
    chunks = load("inputs/chunks.json")
    require(load("graph_bfs/chunks.json") == chunks, "snapshot chunks mismatch")
    chunk_map = {item["chunk_id"]: item for item in chunks}
    validate_hierarchy(graph, hierarchy, root.name)
    for rid, text in reports.items():
        info = meta[rid]
        require(info.get("revision") == root.name and info["community_id"] in hierarchy, "report mixed revision/community")
        community = hierarchy[info["community_id"]]
        require(info.get("level") == community["level"] and info.get("parent") == (community["parent"] or ""),
                "report hierarchy metadata mismatch")
        lines = text.splitlines()
        require(len(lines) >= 3 and lines[0] == f"Community {info['community_id']}; level={info['level']}; parent={community['parent']}"
                and lines[1].startswith("Entities: ") and lines[2] == "Evidence:", "report header mismatch")
        require(all(node in community["nodes"] for node in lines[1][len("Entities: "):].split("; ") if node),
                "report entity outside community")
        allowed = list(report_evidence_rows(graph, set(hierarchy[info["community_id"]]["nodes"])))
        cited = []
        for line in text.splitlines()[3:]:
            match = re.fullmatch(r"\[([^|]+)\|([^\]]*)\] (.+)", line)
            require(match is not None, "missing report provenance")
            chunk, pages, evidence = match.groups()
            require(chunk in chunk_map and any(chunk == src and pages == core.page_label(ps) and evidence in ev
                    for src, ps, ev in allowed), "report evidence not grounded in effective graph")
            if chunk not in cited:
                cited.append(chunk)
        require(bool(cited) or not allowed, "missing report provenance")
        require(cited == report_chunks[rid], "report chunk provenance mismatch")
    config = load("inputs/config.json")
    fp = load("embedding_fingerprint.json")
    check_fingerprint(fp, config, root)
    from model_policy import check_candidate
    check_candidate(root, fp, config)
    inventory = load("index_inventory.json")
    require(inventory.get("fingerprint_sha256") == sha256(canonical_bytes(fp)), "index fingerprint mismatch")
    build_info = load("graph_bfs/build_info.json")
    context = load("inputs/build_context.json")
    require(build_info.get("revision") == root.name, "build info mixed revision")
    require(build_info.get("correction_manifest_sha256") == state["inputs"]["inputs/correction_manifest.json"] and
            build_info.get("signature") == context["signature"] and build_info.get("pdf_sha256") == context["pdf_sha256"],
            "build info source fingerprint mismatch")
    require(inventory.get("revision") == root.name and inventory.get("config_sha256") == state["inputs"]["inputs/config.json"],
            "index inventory revision/config mismatch")
    require(set(inventory.get("collections", {})) == set(COLLECTIONS), "missing collection inventory")
    for name, count in zip(COLLECTIONS, (len(chunks), len(graph), len(reports))):
        require(inventory["collections"][name] == {"revision": root.name, "count": count}, "index inventory count/revision mismatch")
    expected = {"chunks_bfs": {t["chunk_id"]: (t["text"], {"revision": root.name, "doc_name": t["doc_name"],
        "position": t["position"], "pages": core.page_label(t.get("pages", []))}) for t in chunks},
        "entities_bfs": {f"entity_{i}": (n, {"revision": root.name, "type": graph.nodes[n].get("type", ""),
            "community_id": str(graph.nodes[n].get("community_id", ""))}) for i, n in enumerate(graph)},
        "reports_bfs": {f"report_{rid}": (text, {"revision": root.name, "report_id": str(rid),
            "community_id": str(meta[rid]["community_id"]), "level": int(meta[rid]["level"]),
            "parent": str(meta[rid]["parent"] or ""), "part": int(meta[rid]["part"])}) for rid, text in reports.items()}}
    require({getattr(x, "name", x) for x in client.list_collections()} == set(COLLECTIONS), "unexpected Chroma collections")
    for name in COLLECTIONS:
        validate_vectors(client.get_collection(name), expected[name], root.name, fp["dimension"])
    require(not list(root.rglob("*.tmp")), "partial temporary artifact")
    registered = {"revision.json", "acceptance.json"} | set(state["inputs"])
    for entry in state["stages"].values():
        registered.update(entry["sha256"])
    for path in root.rglob("*"):
        inside(root, path)
        relative = path.relative_to(root).as_posix()
        require(not path.is_file() or relative in registered or relative.startswith(("cache/", "chroma_db/")),
                f"unregistered partial artifact: {relative}")
    return dict(schema_version=1, revision=root.name, passed=True,
                stages=state["stages"], inputs=state["inputs"], code_sha256=state["code_sha256"],
                fingerprint_sha256=sha256(canonical_bytes(fp)), chroma_sha256=file_inventory(inside(root, root / "chroma_db")))


def validate_hierarchy(graph, hierarchy, revision):
    roots = [entry for entry in hierarchy.values() if entry.get("level") == 0]
    require(len(roots) == 1 and set(roots[0]["nodes"]) == set(graph) and not roots[0].get("parent"),
            "hierarchy root coverage mismatch")
    for cid, entry in hierarchy.items():
        require(entry.get("revision") == revision and entry.get("id") == cid and
                len(entry["nodes"]) == len(set(entry["nodes"])) and set(entry["nodes"]) <= set(graph),
                "hierarchy mixed revision/nodes")
        if entry["level"]:
            parent = hierarchy.get(entry.get("parent"))
            require(parent is not None and parent["level"] == entry["level"] - 1 and
                    set(entry["nodes"]) <= set(parent["nodes"]), "hierarchy parent mismatch")
        if entry["level"] in (1, 2):
            field = "community_l1" if entry["level"] == 1 else "community_l2"
            require(all(graph.nodes[n].get(field) == cid for n in entry["nodes"]), "graph community mismatch")
            if entry["level"] == 2:
                require(all(graph.nodes[n].get("community_id") == cid for n in entry["nodes"]), "graph leaf mismatch")
    for level in (1, 2):
        members = [n for row in hierarchy.values() if row["level"] == level for n in row["nodes"]]
        require(len(members) == len(set(members)) and set(members) == set(graph), "hierarchy partition coverage mismatch")


def check_acceptance(root, state):
    path = inside(root, root / "acceptance.json")
    require(path.is_file(), "acceptance validation has not run")
    result = json.loads(path.read_bytes())
    require(result.get("schema_version") == 1 and result.get("revision") == root.name and
            result.get("passed") is True, "missing/failed acceptance evidence")
    for key in ("stages", "inputs", "code_sha256"):
        require(result.get(key) == state[key], "acceptance evidence drift")
    from candidate_session import content_inventory
    require(result.get("content_sha256") == content_inventory(root, state), "candidate inventory changed after acceptance")
    require(result.get("isolation", {}).get("exclusive") is True and
            result.get("isolation", {}).get("persistence_complete") is True,
            "NOT_VERIFIED: acceptance has no trusted isolation/persistence evidence")
    if state.get("status") == "staging":
        require(result.get("staging_manifest_sha256") == sha256((root / "revision.json").read_bytes()), "manifest changed after acceptance")
    require(result.get("chroma_sha256") == file_inventory(inside(root, root / "chroma_db")), "Chroma changed after validation")
    config = json.loads((root / "inputs/config.json").read_bytes())
    fp = json.loads((root / "embedding_fingerprint.json").read_bytes())
    check_fingerprint(fp, config, root)
    from model_policy import check_candidate
    check_candidate(root, fp, config)
    require(result.get("fingerprint_sha256") == sha256(canonical_bytes(fp)), "acceptance fingerprint drift")
