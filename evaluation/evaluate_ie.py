"""Layered IE evaluation against an independent gold set.

Layers: mention detection -> entity typing after alignment -> relation extraction
after head/tail alignment. Reports exact, normalized and overlap matching, with
separate checkpoint and final Neo4j-import views.
"""
from __future__ import annotations
import json, re, sys, unicodedata
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convert_to_neo4j import map_relation_to_taxonomy

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "evaluation/ie_gold_v1.json"
MAPPING = ROOT / "evaluation/relation_mapping_v1.json"
CHECKPOINTS = ROOT / "workspace/checkpoints"
IMPORT = ROOT / "workspace/neo4j_import"
OUT = ROOT / "evaluation/ie_evaluation_report_v4.json"
MAPPING_V2 = ROOT / "evaluation/relation_mapping_v2.json"

TYPE_MAP = {
    "Nhân vật": "PERSON", "Khái niệm": "CONCEPT", "Sự kiện": "EVENT",
    "Thời gian": "TIME", "Địa danh": "PLACE", "Tổ chức": "ORGANIZATION",
    "Tác phẩm": "WORK", "Quan điểm": "VIEWPOINT", "Nhóm người": "GROUP",
}

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold().replace("\u00ad", "-")
    return re.sub(r"\s+", " ", s).strip(" .,:;\"'“”‘’()")

def tokens(s: str) -> set[str]:
    return set(re.findall(r"[\wÀ-ỹ]+", norm(s)))

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def f1(tp, predicted, gold):
    p = tp / predicted if predicted else 0.0
    r = tp / gold if gold else 0.0
    return {"tp": tp, "predicted": predicted, "gold": gold, "precision": p,
            "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0}

def gold_data():
    doc = json.loads(GOLD.read_text(encoding="utf-8"))
    by_chunk = {r["chunk_id"]: r for r in doc["records"]}
    entities = []
    relations = []
    for r in doc["records"]:
        cid = r["chunk_id"]
        for e in r["entities"]:
            entities.append({"chunk": cid, "mention": e["mention"], "n": norm(e["mention"]), "type": e["type"], "type_norm": TYPE_MAP.get(e["type"], e["type"])})
        for rel in r["relations"]:
            relations.append({"chunk": cid, "head": norm(rel["head"]), "tail": norm(rel["tail"]), "relation": norm(rel["relation"])})
    return by_chunk, entities, relations

def align_entities(gold, system):
    """Greedy one-to-one alignment; exact > normalized > token overlap."""
    pairs = []
    unused = set(range(len(system)))
    for level in ("exact", "overlap"):
        for gi, g in enumerate(gold):
            if any(x[0] == gi for x in pairs): continue
            candidates = []
            for si in unused:
                s = system[si]
                if level == "exact" and g["n"] == s["n"]: score = 1.0
                elif level == "overlap":
                    gt, st = tokens(g["n"]), tokens(s["n"])
                    inter = len(gt & st); union = len(gt | st)
                    score = inter / union if union else 0.0
                    if not (g["n"] in s["n"] or s["n"] in g["n"] or score >= 0.5): score = 0.0
                else: score = 0.0
                if score: candidates.append((score, si))
            if candidates:
                _, si = max(candidates); pairs.append((gi, si, level)); unused.remove(si)
    return pairs

def relation_core(value: str) -> str:
    value = norm(value)
    value = re.sub(r"^(đã|được|bị|có thể|sẽ)\s+", "", value)
    return re.sub(r"\s+", " ", value).strip()


def score_scope(system_entities, system_relations, gold_entities, gold_relations, mapping):
    alignment = align_entities(gold_entities, system_entities)
    exact_pairs = sum(level == "exact" for _, _, level in alignment)
    overlap_pairs = sum(level == "overlap" for _, _, level in alignment)
    mention_exact = f1(exact_pairs, len(system_entities), len(gold_entities))
    mention_overlap = f1(len(alignment), len(system_entities), len(gold_entities))
    type_tp = sum(1 for gi, si, _ in alignment if gold_entities[gi]["type_norm"] == system_entities[si]["type_norm"])
    typing = f1(type_tp, len(alignment), len(gold_entities))

    aligned = {system_entities[si]["n"]: gold_entities[gi]["n"] for gi, si, _ in alignment}
    gold_by_key = defaultdict(list)
    for ri, r in enumerate(gold_relations):
        gold_by_key[(r["head"], r["tail"])].append(ri)
    gold_by_reverse = defaultdict(list)
    for ri, r in enumerate(gold_relations):
        gold_by_reverse[(r["tail"], r["head"])].append(ri)
    aliases = {norm(k): {relation_core(x) for x in v} for k, v in mapping.get("relation_aliases", {}).items()}
    taxonomy = {norm(k): {norm(x) for x in v} for k, v in mapping["gold_to_system"].items()}
    used = set()
    raw_exact = normalized = semantic = taxonomy_hits = reversed_hits = 0

    for sr in system_relations:
        gh, gt = aligned.get(sr["head"]), aligned.get(sr["tail"])
        if gh is None or gt is None:
            continue
        candidates = [ri for ri in gold_by_key.get((gh, gt), []) if ri not in used]
        if not candidates:
            reversed_candidates = [ri for ri in gold_by_reverse.get((gh, gt), []) if ri not in used]
            if reversed_candidates:
                reversed_hits += 1
                continue
            continue
        ri = candidates[0]
        gr = gold_relations[ri]
        gold_rel = relation_core(gr["relation"])
        system_rel = relation_core(sr["relation"])
        system_taxonomy = map_relation_to_taxonomy(sr["relation"])
        if system_rel == gold_rel:
            normalized += 1
        elif system_rel in aliases.get(gold_rel, set()) or gold_rel in aliases and system_rel in aliases[gold_rel]:
            semantic += 1
        elif system_taxonomy in taxonomy.get(gold_rel, set()):
            taxonomy_hits += 1
        else:
            continue
        used.add(ri)

    # Raw exact is calculated independently so semantic matches do not consume it.
    raw_exact = 0
    raw_used = set()
    for sr in system_relations:
        gh, gt = aligned.get(sr["head"]), aligned.get(sr["tail"])
        if gh is None or gt is None: continue
        for ri in gold_by_key.get((gh, gt), []):
            if ri not in raw_used and norm(sr["relation"]) == norm(gold_relations[ri]["relation"]):
                raw_exact += 1; raw_used.add(ri); break
    relation_denominator = len(system_relations), len(gold_relations)
    return {
        "mention_detection": {"exact": mention_exact, "overlap": mention_overlap, "exact_matches": exact_pairs, "overlap_only_matches": overlap_pairs},
        "entity_typing_after_alignment": typing,
        "relation_after_entity_alignment": {
            "strict_raw": f1(raw_exact, *relation_denominator),
            "strict_normalized": f1(normalized, *relation_denominator),
            "semantic_alias": f1(semantic, *relation_denominator),
            "taxonomy_compatible": f1(taxonomy_hits, *relation_denominator),
            "reversed_direction": {"count": reversed_hits, "gold": len(gold_relations)},
        },
        "system_entity_count": len(system_entities), "system_relation_count": len(system_relations),
    }

def checkpoint_scope(path: Path, gold_by_chunk):
    ents, rels = [], []
    for row in load_jsonl(path):
        cid = row.get("chunk_id")
        if cid not in gold_by_chunk: continue
        for t in row.get("triples", []):
            for name, typ in ((t.get("entity1", ""), t.get("entity1_type", "")), (t.get("entity2", ""), t.get("entity2_type", ""))):
                if name: ents.append({"n": norm(name), "type_norm": TYPE_MAP.get(typ, typ), "surface": name})
            if t.get("entity1") and t.get("entity2"):
                rels.append({"head": norm(t["entity1"]), "tail": norm(t["entity2"]), "relation": norm(t.get("relation", ""))})
    return ents, rels

def final_raw_scope(gold_by_chunk):
    """Build the final IE view from raw checkpoint triples, not Neo4j.

    convert_to_neo4j.py may canonicalize entities, taxonomy-map relations, and
    merge repeated edges. Those are graph-construction operations, so they must
    not replace the extraction output used for IE scoring. This function mirrors
    the checkpoint inputs to the converter and de-duplicates only identical raw
    chunk-local triples.
    """
    raw = {}
    for path in sorted(CHECKPOINTS.glob("*.jsonl")):
        for row in load_jsonl(path):
            cid = row.get("chunk_id")
            if cid not in gold_by_chunk:
                continue
            for t in row.get("triples", []):
                h, tail, rel = t.get("entity1", ""), t.get("entity2", ""), t.get("relation", "")
                if not h or not tail:
                    continue
                key = (cid, norm(h), norm(rel), norm(tail), norm(t.get("entity1_type", "")), norm(t.get("entity2_type", "")))
                raw[key] = t
    ents, rels = [], []
    for (cid, h, rel, tail, ht, tt), t in raw.items():
        ents.append({"n": h, "type_norm": TYPE_MAP.get(t.get("entity1_type", ""), ht), "surface": t.get("entity1", "")})
        ents.append({"n": tail, "type_norm": TYPE_MAP.get(t.get("entity2_type", ""), tt), "surface": t.get("entity2", "")})
        rels.append({"head": h, "tail": tail, "relation": rel})
    return ents, rels


def normalized_graph_scope(gold_by_chunk):
    """Optional graph view; never used as the primary IE score."""
    entities = load_jsonl(IMPORT / "entities.jsonl")
    by_id = {e["entity_id"]: e for e in entities}
    mentions = load_jsonl(IMPORT / "mentions.jsonl")
    ents = [{"n": norm(m["surface"]), "type_norm": by_id[m["entity_id"]]["type"], "surface": m["surface"]}
            for m in mentions if m["chunk_id"] in gold_by_chunk and m.get("entity_id") in by_id]
    relations = {r["rel_id"]: r for r in load_jsonl(IMPORT / "relations.jsonl")}
    rels = []
    for ev in load_jsonl(IMPORT / "evidences.jsonl"):
        if ev.get("chunk_id") not in gold_by_chunk or ev.get("rel_id") not in relations:
            continue
        rel = relations[ev["rel_id"]]
        if rel["head_id"] in by_id and rel["tail_id"] in by_id:
            rels.append({"head": norm(by_id[rel["head_id"]]["canonical_name"]), "tail": norm(by_id[rel["tail_id"]]["canonical_name"]), "relation": norm(rel["relation_original"])})
    return ents, rels

def main():
    gold_by_chunk, all_gold_e, all_gold_r = gold_data()
    mapping_path = MAPPING_V2 if MAPPING_V2.exists() else MAPPING
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    reports = {}
    for path in sorted(CHECKPOINTS.glob("*.jsonl")):
        e, r = checkpoint_scope(path, gold_by_chunk)
        reports[path.stem] = score_scope(e, r, all_gold_e, all_gold_r, mapping)
    e, r = final_raw_scope(gold_by_chunk)
    reports["final_raw_checkpoints"] = score_scope(e, r, all_gold_e, all_gold_r, mapping)
    ge, gr = normalized_graph_scope(gold_by_chunk)
    reports["normalized_graph_diagnostic"] = score_scope(ge, gr, all_gold_e, all_gold_r, mapping)
    report = {"schema_version": "ie-layered-eval-v4", "gold": str(GOLD.relative_to(ROOT)), "mapping": str(mapping_path.relative_to(ROOT)), "gold_chunks": len(gold_by_chunk), "gold_entities": len(all_gold_e), "gold_relations": len(all_gold_r), "primary_report": "final_raw_checkpoints", "diagnostic_report": "normalized_graph_diagnostic", "reports": reports, "error_review_template": "evaluation/ie_error_review_v1.jsonl", "matching_policy": "raw exact, normalized, semantic alias, taxonomy-compatible, and reversed-direction counts are reported separately after head/tail alignment", "important_separation": "Primary IE scores use raw checkpoint triples before canonicalization, taxonomy mapping, and graph edge merging. Neo4j import is diagnostic only."}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
