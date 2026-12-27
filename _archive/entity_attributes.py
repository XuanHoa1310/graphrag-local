"""Grounded node attributes; no synthetic edges or metadata vote adjustments."""
import copy

from correction_layer import require, sha256


def check_canonical_map(current, baseline, allowed_removed=()):
    """Removed entities are allowed; new keys or changed targets need review."""
    unexpected = {key: value for key, value in current.items()
                  if key not in baseline or baseline[key] != value}
    require(not unexpected, f"unapproved canonical map changes: {unexpected}")
    require(set(baseline) - set(current) <= set(allowed_removed),
            "unapproved canonical map removals")


def attach_attributes(graph, attributes, canonical_map, revision):
    require(attributes.get("schema_version") == 1 and attributes.get("revision") == revision,
            "attribute revision/schema mismatch")
    prepared = []
    for original_node, properties in attributes["nodes"].items():
        node = canonical_map.get(original_node)
        require(node is not None and node in graph, f"attribute target missing: {original_node}")
        require(set(properties) <= {"names", "background"}, "unsupported attribute property")
        if properties.get("names"):
            # A name assertion cannot silently migrate onto a differently resolved person.
            require(node == original_node and graph.nodes[node].get("type") == "Nhân vật",
                    "person name target changed or has the wrong type")
        for values in properties.values():
            for value in values:
                require(bool(value.get("sources")), "attribute has no provenance")
                for source in value["sources"]:
                    require(source.get("correction_revision") == revision,
                            "attribute source revision mismatch")
                    require(sha256(source["evidence"].encode("utf-8")) == source["evidence_sha256"],
                            "attribute evidence hash mismatch")
        for key, values in properties.items():
            require(key not in graph.nodes[node] or graph.nodes[node][key] == values,
                    "conflicting existing node attributes")
        prepared.append((node, copy.deepcopy(properties)))
    for node, properties in prepared:
        data = graph.nodes[node]
        for key, values in properties.items():
            data[key] = values
        aliases = list(data.get("aliases", []))
        for name in data.get("names", []):
            if name["value"] != node and name["value"] not in aliases:
                aliases.append(name["value"])
        data["aliases"] = aliases
    graph.graph["revision"] = revision


def attribute_sources(graph, nodes=None):
    """Yield provenance, not graph facts; signatures remain on each source."""
    for node in graph.nodes if nodes is None else nodes:
        for key in ("names", "background"):
            for attribute in graph.nodes[node].get(key, []):
                for source in attribute["sources"]:
                    yield node, key, attribute, source


def attribute_embedding_text(data):
    rows = []
    for key in ("names", "background"):
        for value in data.get(key, []):
            kind = value.get("name_kind", value.get("value_kind", ""))
            rows.append(f"{key}: {value['value']} ({kind})")
            for source in value["sources"]:
                rows.append(f"Source: {source['source_chunk_id']} pages={source['pages']}; "
                            f"Evidence: {source['evidence']}")
    return "\n".join(rows)


def report_evidence_rows(graph, allowed):
    """Edge and attribute evidence share deduplication, never an invented edge."""
    seen = set()
    for subject, obj, data in graph.edges(data=True):
        if subject in allowed or obj in allowed:
            evidence, chunk = data.get("evidence", "").strip(), data.get("source_chunk")
            if evidence and chunk and (evidence, chunk) not in seen:
                seen.add((evidence, chunk))
                yield chunk, data.get("pages", []), evidence
    for _, _, _, source in attribute_sources(graph, allowed):
        evidence, chunk = source["evidence"], source["source_chunk_id"]
        if (evidence, chunk) not in seen:
            seen.add((evidence, chunk))
            yield chunk, source["pages"], evidence
