"""
Phuong an B: Convert du lieu GraphRAG hien co sang Neo4j format
- Enrich voi offset chinh xac
- Map relation sang taxonomy
- Tao mentions voi vi tri

Chay: python convert_to_neo4j.py
"""

import json
import sys

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import hashlib
import re
import unicodedata
from pathlib import Path
from collections import Counter

# =============================================================================
# 1. Utilities
# =============================================================================

def nfc(s: str) -> str:
    """Chuẩn hóa Unicode NFC"""
    return unicodedata.normalize("NFC", s)

def fold(s: str) -> str:
    """Chuẩn hóa: NFC + lowercase + gộp khoảng trắng"""
    return re.sub(r"\s+", " ", nfc(s).casefold()).strip()

def make_id(prefix: str, *parts) -> str:
    """Tạo ID từ hash SHA1"""
    content = "|".join(str(p) for p in parts)
    return prefix + hashlib.sha1(content.encode()).hexdigest()[:12]

# =============================================================================
# 2. Load dữ liệu hiện có
# =============================================================================

def load_existing_triples(workspace: Path) -> list:
    """Doc tat ca triples tu checkpoints"""
    triples = []
    checkpoints_dir = workspace / "checkpoints"

    # Tim file extraction va recall moi nhat
    extraction_files = sorted(checkpoints_dir.glob("extraction_*.jsonl"))
    recall_files = sorted(checkpoints_dir.glob("recall_*.jsonl"))

    for filepath in extraction_files + recall_files:
        pass_name = "extraction" if "extraction" in filepath.name else "recall"
        print(f"  Loading {filepath.name}...")

        try:
            # Doc toan bo file truoc
            content = filepath.read_text(encoding="utf-8")
            for line in content.split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    for t in rec.get("triples", []):
                        t["_pass"] = pass_name
                        t["_source_file"] = filepath.name
                        triples.append(t)
                except json.JSONDecodeError:
                    continue
        except Exception as e:
            print(f"  ERROR reading {filepath.name}: {e}")
            continue

    print(f"  Total: {len(triples)} triples")
    return triples


def load_chunks(workspace: Path) -> dict:
    """Load chunks de tinh offset"""
    # Thu cac vi tri co the
    possible_paths = [
        workspace / "graph_bfs" / "chunks.json",
        workspace / "intermediate" / "chunks.json",
    ]

    for path in possible_paths:
        if path.exists():
            print(f"  Loading chunks from {path.name}...")
            try:
                content = path.read_text(encoding="utf-8")
                chunks_list = json.loads(content)
                return {c["chunk_id"]: c for c in chunks_list}
            except Exception as e:
                print(f"  ERROR reading {path.name}: {e}")
                continue

    print("  WARNING: chunks.json not found!")
    return {}

# =============================================================================
# 3. Type mapping
# =============================================================================

TYPE_MAP = {
    "Nhân vật": "PERSON",
    "Sự kiện": "EVENT",
    "Thời gian": "TIME",
    "Địa danh": "PLACE",
    "Tác phẩm": "WORK",
    "Tổ chức": "ORGANIZATION",
    "Khái niệm": "CONCEPT",
    "Quan điểm": "VIEWPOINT",
}

def map_relation_to_taxonomy(relation: str) -> str:
    """Map free-form relation sang taxonomy chuan"""
    rel = relation.lower().strip()

    # 1. PART_OF: chỉ dùng cho quan hệ bộ phận - toàn thể thực sự.
    if any(w in rel for w in ["bao gồm", "gồm có", "gồm", "thuộc", "nằm trong",
                               "là một phần", "là thành phần"]):
        return "PART_OF"

    # 2. ASSOCIATED_WITH: liên hệ/đồng hành nhưng không khẳng định bao hàm.
    if any(w in rel for w in ["gắn với", "gắn liền", "liên hệ chặt chẽ",
                               "thống nhất với", "kết hợp với", "liên quan đến"]):
        return "ASSOCIATED_WITH"

    # 3. AUTHORED: chủ thể viết/biên soạn tác phẩm.
    if any(w in rel for w in ["viết", "biên soạn", "soạn thảo", "sáng tác"]):
        return "AUTHORED"

    # 4. DEVELOPS: chủ thể xây dựng/phát triển tư tưởng hoặc tổ chức.
    if any(w in rel for w in ["sáng lập", "xây dựng", "phát triển", "đề ra",
                               "khởi xướng", "sáng tạo", "hình thành", "xác lập",
                               "rèn luyện", "vun trồng", "khai sinh", "đề xuất"]):
        return "DEVELOPS"

    # 3. CAUSES: nguyen nhan truc tiep -> ket qua
    if any(w in rel for w in ["gây ra", "gây nên", "tạo ra", "sinh ra", "làm cho",
                               "dẫn tới", "đưa tới", "mang lại"]):
        return "CAUSES"

    # 4. LEADS_TO: tien de, qua trinh -> dich
    if any(w in rel for w in ["dẫn đến", "tiến tới", "hướng tới", "đưa đến",
                               "mở ra", "tiến đến", "chuyển sang"]):
        return "LEADS_TO"

    # 5. INFLUENCES: ben tac dong -> ben chiu
    if any(w in rel for w in ["ảnh hưởng", "tác động", "chi phối", "quyết định",
                               "lãnh đạo", "chỉ đạo", "định hướng", "thúc đẩy",
                               "tìm thấy", "tìm ra", "phát hiện"]):
        return "INFLUENCES"

    # 6. PARTICIPATES_IN: nguoi, to chuc -> su kien
    if any(w in rel for w in ["tham gia", "gia nhập", "tham dự", "góp phần",
                               "đóng góp", "cống hiến", "ra đi", "đến"]):
        return "PARTICIPATES_IN"

    # 7. OCCURS_IN: su kien -> thoi gian, noi
    if any(w in rel for w in ["xảy ra", "diễn ra", "được tổ chức", "thành lập vào",
                               "ra đời", "được thành lập", "bắt đầu", "kết thúc"]):
        return "OCCURS_IN"

    # 8. LOCATED_IN: noi, to chuc -> noi
    if any(w in rel for w in ["nằm ở", "thuộc về", "đặt tại", "có trụ sở", "tại"]):
        return "LOCATED_IN"

    # 9. SUPPORTS: ben ung ho -> doi tuong
    if any(w in rel for w in ["ủng hộ", "bảo vệ", "đấu tranh cho", "cổ vũ",
                               "tán thành", "khẳng định", "nêu cao", "giương cao",
                               "đặt lên hàng đầu", "coi trọng", "đề cao", "tôn vinh",
                               "cho rằng", "nhận định", "đánh giá"]):
        return "SUPPORTS"

    # 10. OPPOSES: ben phan doi -> doi tuong
    if any(w in rel for w in ["phản đối", "chống lại", "đấu tranh chống",
                               "bác bỏ", "phê phán", "lên án", "phản bác"]):
        return "OPPOSES"

    # 11. HAS_CHARACTERISTIC: chu the -> dac diem
    if any(w in rel for w in ["có đặc điểm", "mang tính", "thể hiện",
                               "biểu hiện", "có tính chất", "coi là", "xem là",
                               "được coi là", "được xem là", "có", "mang",
                               "có những tên gọi", "còn gọi là"]):
        return "HAS_CHARACTERISTIC"

    # 12. PRODUCES: tao ra san pham
    if any(w in rel for w in ["đã ký", "ký kết", "ban hành", "công bố",
                               "ra", "đưa ra", "xác định", "thiết lập"]):
        return "DEVELOPS"

    # 13. Special case: "la" voi context
    if rel == "là" or rel.startswith("là "):
        rest = rel[3:] if len(rel) > 3 else ""
        if any(w in rest for w in ["nền tảng", "cơ sở", "kim chỉ nam", "ngọn cờ",
                                    "bộ phận", "thành phần"]):
            return "PART_OF"
        if any(w in rest for w in ["kết quả", "sản phẩm", "thành quả"]):
            return "CAUSES"
        if any(w in rest for w in ["người", "nhà", "vị", "lãnh tụ"]):
            return "HAS_CHARACTERISTIC"
        return "HAS_CHARACTERISTIC"  # Default for "la"

    # 14. Catch more patterns
    if "thắng lợi" in rel:
        return "CAUSES"
    if "do" in rel and len(rel.split()) <= 3:
        return "CAUSES"

    # Default - giu RELATED_TO cho cac quan he chua xac dinh
    return "RELATED_TO"

# =============================================================================
# 4. Build Entities
# =============================================================================

def build_entity_registry(triples: list) -> dict:
    """Tạo danh sách entities với ID duy nhất"""
    entities = {}
    counter = 0

    for t in triples:
        for side in ["entity1", "entity2"]:
            name = t.get(side, "")
            etype = t.get(f"{side}_type", "CONCEPT")

            if not name:
                continue

            # Dùng tên đã chuẩn hóa làm key
            key = fold(name)

            if key not in entities:
                entities[key] = {
                    "entity_id": f"ent_{counter:05d}",
                    "canonical_name": name,
                    "type": TYPE_MAP.get(etype, "CONCEPT"),
                    "name_folded": key.replace(" ", ""),
                    "aliases": [],
                    "aliases_folded": [],
                    "mention_count": 0
                }
                counter += 1

            entities[key]["mention_count"] += 1

            # Nếu tên khác canonical, thêm vào aliases
            if name != entities[key]["canonical_name"]:
                if name not in entities[key]["aliases"]:
                    entities[key]["aliases"].append(name)
                    entities[key]["aliases_folded"].append(fold(name))

    return entities

# =============================================================================
# 5. Build Relations với Taxonomy
# =============================================================================

def build_relations_with_taxonomy(triples: list, entities: dict) -> tuple:
    """Tạo relations với taxonomy mapping"""
    relations = {}
    taxonomy_stats = Counter()
    skipped = 0

    for t in triples:
        head_name = t.get("entity1", "")
        tail_name = t.get("entity2", "")

        head_key = fold(head_name)
        tail_key = fold(tail_name)

        # Skip nếu entity không tồn tại
        if head_key not in entities or tail_key not in entities:
            skipped += 1
            continue

        head_id = entities[head_key]["entity_id"]
        tail_id = entities[tail_key]["entity_id"]

        # Map sang taxonomy
        relation_original = t.get("relation", "")
        relation_type = map_relation_to_taxonomy(relation_original)

        taxonomy_stats[relation_type] += 1

        # rel_id dùng relation_type
        rel_id = make_id("rel_", head_id, relation_type, tail_id)

        if rel_id not in relations:
            relations[rel_id] = {
                "rel_id": rel_id,
                "head_id": head_id,
                "tail_id": tail_id,
                "relation": relation_type,
                "relation_original": relation_original,
                "support_count": 0
            }

        relations[rel_id]["support_count"] += 1

    if skipped:
        print(f"  Skipped {skipped} triples (missing entity)")

    return relations, taxonomy_stats

# =============================================================================
# 6. Build Evidences với Offset
# =============================================================================

def find_quote_offset(quote: str, chunk_text: str) -> tuple:
    """Tìm vị trí chính xác của quote trong chunk"""
    if not quote or not chunk_text:
        return -1, -1

    # Chuẩn hóa
    quote_norm = re.sub(r'\s+', ' ', nfc(quote).strip())
    text_norm = re.sub(r'\s+', ' ', nfc(chunk_text))

    # Exact match
    idx = text_norm.find(quote_norm)
    if idx >= 0:
        return idx, idx + len(quote_norm)

    # Thử match với substring ngắn hơn (đầu quote)
    if len(quote_norm) > 50:
        short_quote = quote_norm[:50]
        idx = text_norm.find(short_quote)
        if idx >= 0:
            # Tìm điểm kết thúc hợp lý
            end_idx = min(idx + len(quote_norm) + 20, len(text_norm))
            return idx, end_idx

    # Fuzzy match
    try:
        from rapidfuzz import fuzz

        best_start, best_end, best_score = -1, -1, 0
        window_size = len(quote_norm)

        # Sliding window
        for start in range(0, max(1, len(text_norm) - window_size + 1), 20):
            end = min(start + window_size + 50, len(text_norm))
            candidate = text_norm[start:end]

            score = fuzz.partial_ratio(quote_norm[:100], candidate)
            if score > best_score and score >= 80:
                best_score = score
                best_start = start
                best_end = min(start + window_size, len(text_norm))

        if best_start >= 0:
            return best_start, best_end

    except ImportError:
        pass

    return -1, -1


def build_evidences_with_offset(triples: list, entities: dict, relations: dict,
                                 chunks: dict) -> tuple:
    """Tạo evidence với offset chính xác"""
    evidences = []
    stats = {"found": 0, "missing": 0, "no_chunk": 0}

    for t in triples:
        head_name = t.get("entity1", "")
        tail_name = t.get("entity2", "")

        head_key = fold(head_name)
        tail_key = fold(tail_name)

        if head_key not in entities or tail_key not in entities:
            continue

        head_id = entities[head_key]["entity_id"]
        tail_id = entities[tail_key]["entity_id"]

        relation_type = map_relation_to_taxonomy(t.get("relation", ""))
        rel_id = make_id("rel_", head_id, relation_type, tail_id)

        # Lấy chunk
        chunk_id = t.get("source_chunk_id", "")
        chunk = chunks.get(chunk_id, {})
        chunk_text = chunk.get("text", "")

        quote = t.get("evidence", "")

        if not chunk_text:
            stats["no_chunk"] += 1
            char_start, char_end = -1, -1
        else:
            char_start, char_end = find_quote_offset(quote, chunk_text)
            if char_start >= 0:
                stats["found"] += 1
            else:
                stats["missing"] += 1

        # Lấy page
        pages = t.get("pages", [])
        page = pages[0] if pages else None
        page_end = pages[-1] if pages else page

        evidence_id = make_id("ev_", rel_id, chunk_id, char_start, char_end)

        evidences.append({
            "evidence_id": evidence_id,
            "rel_id": rel_id,
            "chunk_id": chunk_id,
            "quote": quote,
            "char_start": char_start,
            "char_end": char_end,
            "page": page,
            "page_end": page_end
        })

    return evidences, stats

# =============================================================================
# 7. Build Mentions
# =============================================================================

def find_entity_positions(entity_name: str, chunk_text: str) -> list:
    """Tìm tất cả vị trí xuất hiện của entity trong chunk"""
    if not entity_name or not chunk_text:
        return []

    positions = []
    text_lower = chunk_text.lower()
    name_lower = entity_name.lower()

    # Exact match (case insensitive)
    start = 0
    while True:
        idx = text_lower.find(name_lower, start)
        if idx < 0:
            break
        positions.append((idx, idx + len(entity_name)))
        start = idx + 1

    return positions


def build_mentions(triples: list, entities: dict, chunks: dict) -> list:
    """Tạo mentions với vị trí trong chunk"""
    mentions = []
    seen = set()  # Để loại trùng
    mention_counter = 0

    # Duyệt qua tất cả triples
    for t in triples:
        chunk_id = t.get("source_chunk_id", "")
        chunk = chunks.get(chunk_id, {})
        chunk_text = chunk.get("text", "")

        if not chunk_text:
            continue

        for side in ["entity1", "entity2"]:
            name = t.get(side, "")
            if not name:
                continue

            entity_key = fold(name)
            if entity_key not in entities:
                continue

            entity_id = entities[entity_key]["entity_id"]

            # Tìm vị trí
            positions = find_entity_positions(name, chunk_text)

            for char_start, char_end in positions:
                # Check trùng
                key = (chunk_id, char_start, char_end, entity_id)
                if key in seen:
                    continue
                seen.add(key)

                surface = chunk_text[char_start:char_end]

                mentions.append({
                    "mention_id": f"m_{chunk_id}_{mention_counter:05d}",
                    "chunk_id": chunk_id,
                    "surface": surface,
                    "char_start": char_start,
                    "char_end": char_end,
                    "source": "llm",
                    "entity_id": entity_id
                })
                mention_counter += 1

    return mentions

# =============================================================================
# 8. Export
# =============================================================================

def export_jsonl(output_dir: Path, name: str, data: list):
    """Export một file JSONL"""
    filepath = output_dir / f"{name}.jsonl"
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  {name}.jsonl: {len(data)} records")


def export_all(output_dir: Path, entities: dict, relations: dict,
               evidences: list, mentions: list):
    """Export tất cả ra JSONL"""
    output_dir.mkdir(parents=True, exist_ok=True)

    export_jsonl(output_dir, "entities", list(entities.values()))
    export_jsonl(output_dir, "relations", list(relations.values()))
    export_jsonl(output_dir, "evidences", evidences)
    export_jsonl(output_dir, "mentions", mentions)

    # Tạo manifest
    manifest = {
        "version": "neo4j_v1",
        "counts": {
            "entities": len(entities),
            "relations": len(relations),
            "evidences": len(evidences),
            "mentions": len(mentions)
        }
    }

    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  manifest.json: created")

# =============================================================================
# 9. Main
# =============================================================================

def main():
    print("=" * 60)
    print("PHUONG AN B: Convert to Neo4j Format")
    print("=" * 60)

    workspace = Path("workspace")
    output_dir = Path("workspace/neo4j_import")

    # 1. Load dữ liệu
    print("\n[1/7] Loading existing triples...")
    triples = load_existing_triples(workspace)

    if not triples:
        print("ERROR: No triples found!")
        return

    print("\n[2/7] Loading chunks...")
    chunks = load_chunks(workspace)
    print(f"  Loaded {len(chunks)} chunks")

    # 2. Build entities
    print("\n[3/7] Building entity registry...")
    entities = build_entity_registry(triples)
    print(f"  Created {len(entities)} unique entities")

    # Type distribution
    type_dist = Counter(e["type"] for e in entities.values())
    print("  Type distribution:")
    for t, c in type_dist.most_common():
        print(f"    {t}: {c}")

    # 3. Build relations
    print("\n[4/7] Building relations with taxonomy...")
    relations, taxonomy_stats = build_relations_with_taxonomy(triples, entities)
    print(f"  Created {len(relations)} unique relations")
    print("  Taxonomy distribution:")
    for t, c in taxonomy_stats.most_common():
        print(f"    {t}: {c}")

    # 4. Build evidences
    print("\n[5/7] Building evidences with offsets...")
    evidences, ev_stats = build_evidences_with_offset(triples, entities, relations, chunks)
    print(f"  Created {len(evidences)} evidences")
    print(f"  Offset found: {ev_stats['found']}, missing: {ev_stats['missing']}, no_chunk: {ev_stats['no_chunk']}")

    # 5. Build mentions
    print("\n[6/7] Building mentions...")
    mentions = build_mentions(triples, entities, chunks)
    print(f"  Created {len(mentions)} mentions")

    # 6. Export
    print("\n[7/7] Exporting JSONL files...")
    export_all(output_dir, entities, relations, evidences, mentions)

    # Summary
    print("\n" + "=" * 60)
    print("CONVERSION COMPLETE")
    print("=" * 60)
    print(f"Output directory: {output_dir.absolute()}")
    print(f"\nFiles created:")
    print(f"  - entities.jsonl   ({len(entities)} records)")
    print(f"  - relations.jsonl  ({len(relations)} records)")
    print(f"  - evidences.jsonl  ({len(evidences)} records)")
    print(f"  - mentions.jsonl   ({len(mentions)} records)")
    print(f"  - manifest.json")

    # Offset coverage
    offset_coverage = ev_stats['found'] / max(ev_stats['found'] + ev_stats['missing'], 1) * 100
    print(f"\nOffset coverage: {offset_coverage:.1f}%")

    if ev_stats['missing'] > 0:
        print(f"WARNING: {ev_stats['missing']} evidences missing offset (char_start=-1)")


if __name__ == "__main__":
    main()
