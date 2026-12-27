"""Deterministic post-processing evaluation over existing IE checkpoints.

This never calls the LLM and never overwrites the baseline IE report. It records
only conservative text normalization and rejects obvious clause/entity fragments.
The resulting score is diagnostic/postprocessed, not raw extraction quality.
"""
from __future__ import annotations
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from convert_to_neo4j import map_relation_to_taxonomy
from evaluate_ie import gold_data, final_raw_scope, score_scope, norm

OUT = ROOT / "evaluation" / "ie_postprocessed_report_v1.json"
DETAILS = ROOT / "evaluation" / "ie_postprocessed_changes_v1.jsonl"

DASHES = re.compile(r"[\u2010-\u2015\u2212\-]+")
LEADING_AUX = re.compile(r"^(đã|được|bị|đang|sẽ)\s+", re.I)
CLAUSE = re.compile(
    r"\b(ra đi|tìm thấy|xác định|khẳng định|được bầu|đã đào tạo|chú trọng|bao gồm|góp phần)\b",
    re.I,
)
WRAPPER = re.compile(r"^(vai trò|nội dung|sức mạnh|nhiệm vụ|mục tiêu)\b.*\bcủa\b", re.I)


def canonical_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("\u00ad", " ").replace("\u200b", "")
    value = DASHES.sub(" - ", value)
    return re.sub(r"\s+", " ", value).strip(" .,:;\"'“”‘’()")


def clean_post_entity(value: str) -> str:
    value = canonical_text(value)
    folded = value.casefold()
    if folded == "đức":
        return ""
    if CLAUSE.search(folded) or WRAPPER.search(folded):
        return ""
    if sum(folded.split().count(x) for x in ("của", "với", "trong", "theo", "bằng")) >= 2:
        return ""
    return value


def clean_post_relation(value: str) -> str:
    value = canonical_text(value)
    return LEADING_AUX.sub("", value).strip()


def postprocess_scope(entities, relations):
    changed = []
    entity_map = {}
    cleaned_entities = []
    for entity in entities:
        before = entity.get("surface", entity.get("n", ""))
        after = clean_post_entity(before)
        if not after:
            changed.append({"kind": "entity", "before": before, "after": "", "action": "rejected"})
            continue
        item = dict(entity)
        item["surface"] = after
        item["n"] = norm(after)
        entity_map[entity.get("n", norm(before))] = item["n"]
        cleaned_entities.append(item)
        if after != before:
            changed.append({"kind": "entity", "before": before, "after": after, "action": "normalized"})

    cleaned_relations = []
    valid_names = {e["n"] for e in cleaned_entities}
    for relation in relations:
        item = dict(relation)
        head = entity_map.get(relation["head"], norm(canonical_text(relation["head"])))
        tail = entity_map.get(relation["tail"], norm(canonical_text(relation["tail"])))
        rel = clean_post_relation(relation["relation"])
        if head not in valid_names or tail not in valid_names:
            changed.append({"kind": "relation", "before": relation, "action": "rejected_missing_entity"})
            continue
        item.update(head=head, tail=tail, relation=norm(rel))
        cleaned_relations.append(item)
        if item["relation"] != relation["relation"]:
            changed.append({"kind": "relation", "before": relation["relation"], "after": item["relation"], "action": "normalized"})
    return cleaned_entities, cleaned_relations, changed


def relation_only_diagnostic(system_relations, gold_relations):
    """Relation matching after gold head/tail names are treated as aligned.

    This is diagnostic only and must not replace end-to-end relation F1.
    """
    gold_pairs = {(r["head"], r["tail"]): r["relation"] for r in gold_relations}
    predicted = 0
    matched = 0
    for relation in system_relations:
        key = (relation["head"], relation["tail"])
        if key not in gold_pairs:
            continue
        predicted += 1
        if relation["relation"] == gold_pairs[key]:
            matched += 1
    return {"matched": matched, "aligned_pairs": predicted, "gold_relations": len(gold_relations),
            "accuracy_on_aligned_pairs": matched / predicted if predicted else 0.0}


def main():
    gold_by_chunk, gold_entities, gold_relations = gold_data()
    mapping = json.loads((ROOT / "evaluation" / "relation_mapping_v2.json").read_text(encoding="utf-8"))
    raw_entities, raw_relations = final_raw_scope(gold_by_chunk)
    entities, relations, changes = postprocess_scope(raw_entities, raw_relations)
    report = {
        "schema_version": "ie-postprocessed-v1",
        "baseline_report": "evaluation/ie_evaluation_report.json",
        "comparison_report": "evaluation/ie_evaluation_report_v4.json",
        "gold_chunks": len(gold_by_chunk), "gold_entities": len(gold_entities), "gold_relations": len(gold_relations),
        "raw_scope": score_scope(raw_entities, raw_relations, gold_entities, gold_relations, mapping),
        "postprocessed_scope": score_scope(entities, relations, gold_entities, gold_relations, mapping),
        "relation_only_diagnostic": relation_only_diagnostic(relations, gold_relations),
        "changes_count": len(changes),
        "policy": "Conservative deterministic normalization and rejection only; no LLM regeneration and no inferred relations.",
        "warning": "Postprocessed scores are diagnostic and must not replace raw extraction scores in the main result table."
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with DETAILS.open("w", encoding="utf-8") as stream:
        for change in changes:
            stream.write(json.dumps(change, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "changes": len(changes),
                      "raw_relation": report["raw_scope"]["relation_after_entity_alignment"],
                      "postprocessed_relation": report["postprocessed_scope"]["relation_after_entity_alignment"],
                      "relation_only": report["relation_only_diagnostic"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
