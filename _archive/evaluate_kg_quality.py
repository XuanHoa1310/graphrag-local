"""Evaluate a trusted NetworkX graph snapshot."""
import argparse
import json
import pickle
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
from rapidfuzz import fuzz

FIELDS = ("source_chunk", "evidence", "pages")


def present(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def evaluate(graph, threshold=85.0):
    if not isinstance(graph, nx.Graph):
        raise ValueError("Input is not a NetworkX graph")
    types = Counter()
    for _, data in graph.nodes(data=True):
        category = data.get("type") or data.get("category")
        if category is not None:
            types[str(category)] += 1
    # Canonical entity names are node IDs in this project.
    pairs = []
    for a, b in combinations(graph.nodes, 2):
        score = fuzz.ratio(str(a).strip().casefold(), str(b).strip().casefold())
        if score > threshold:
            pairs.append({"node_1": str(a), "node_2": str(b), "similarity_percent": round(score, 2)})
    pairs.sort(key=lambda p: (-p["similarity_percent"], p["node_1"], p["node_2"]))
    complete = 0
    missing = Counter()
    # MultiGraph edges include every parallel relation.
    for _, _, data in graph.edges(data=True):
        absent = [field for field in FIELDS if not present(data.get(field))]
        complete += not absent
        missing.update(absent)
    edges = graph.number_of_edges()
    return {
        "nodes": graph.number_of_nodes(), "edges": edges,
        "entity_types": dict(sorted(types.items())),
        "isolated_nodes": nx.number_of_isolates(graph),
        "hubs_degree_gt_30": sum(degree > 30 for _, degree in graph.degree()),
        "duplicate_threshold_percent_exclusive": threshold, "duplicate_pairs": pairs,
        "provenance": {"required_fields": list(FIELDS), "complete_edges": complete,
                       "complete_percent": round(100 * complete / edges, 2) if edges else 0.0,
                       "missing_by_field": dict(missing)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="Trusted .gpickle snapshot")
    parser.add_argument("--output", type=Path, default=Path("kg_evaluation_report.json"))
    parser.add_argument("--threshold", type=float, default=85.0)
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 100:
        parser.error("--threshold must be between 0 and 100")
    try:
        # Pickle may execute code; load only snapshots from trusted sources.
        with args.graph.open("rb") as stream:
            graph = pickle.load(stream)
        report = evaluate(graph, args.threshold)
        report["graph_file"] = str(args.graph.resolve())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, pickle.UnpicklingError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Nodes: {report['nodes']} | Edges: {report['edges']}")
    print(f"Entity types: {report['entity_types']}")
    print(f"Isolated nodes: {report['isolated_nodes']} | Hubs (degree > 30): {report['hubs_degree_gt_30']}")
    print(f"Potential duplicate pairs (> {args.threshold}%): {len(report['duplicate_pairs'])}")
    for pair in report["duplicate_pairs"]:
        print(f"  {pair['node_1']} <-> {pair['node_2']}: {pair['similarity_percent']}%")
    p = report["provenance"]
    print(f"Edges with complete provenance: {p['complete_edges']}/{report['edges']} ({p['complete_percent']}%)")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
