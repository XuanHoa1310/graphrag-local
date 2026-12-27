"""Build an independent, human-authored IE gold set from source chunks.

This file deliberately does not import or read any extraction checkpoint, Neo4j
export, or system-generated entity/relation file. The annotations below were
written from direct inspection of the textbook chunk text.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "workspace" / "graph_bfs" / "chunks.json"
OUT = ROOT / "evaluation" / "ie_gold_v1.json"

# Annotation schema: entity mentions are exact strings in the source text;
# relations have a direct evidence quote from the same source chunk.
ANNOTATIONS = {
    "GiaotrinhTTHCM_clean.pdf_chunk_3": {
        "entities": [
            ("tư tưởng Hồ Chí Minh", "Khái niệm"),
            ("cách mạng Việt Nam", "Khái niệm"),
            ("Việt Nam", "Địa danh"),
            ("độc lập dân tộc", "Khái niệm"),
            ("chủ nghĩa xã hội", "Khái niệm"),
        ],
        "relations": [
            ("độc lập dân tộc", "gắn liền với", "chủ nghĩa xã hội",
             "con đường phát triển của dân tộc Việt Nam là độc lập dân tộc gắn liền với chủ nghĩa xã hội"),
            ("tư tưởng Hồ Chí Minh", "giải quyết vấn đề", "cách mạng Việt Nam",
             "hệ thống quan điểm toàn diện và sâu sắc về những vấn đề cơ bản của cách mạng Việt Nam"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_4": {
        "entities": [
            ("độc lập dân tộc", "Khái niệm"),
            ("chủ nghĩa xã hội", "Khái niệm"),
            ("Đảng Cộng sản Việt Nam", "Tổ chức"),
            ("Nhà nước cách mạng", "Tổ chức"),
            ("nhân dân Việt Nam", "Nhóm người"),
            ("chủ nghĩa Mác - Lênin", "Khái niệm"),
            ("Hồ Chí Minh", "Nhân vật"),
        ],
        "relations": [
            ("độc lập dân tộc", "gắn liền với", "chủ nghĩa xã hội",
             "con đường phát triển của dân tộc Việt Nam là độc lập dân tộc gắn liền với chủ nghĩa xã hội"),
            ("Đảng Cộng sản Việt Nam", "lãnh đạo", "cách mạng Việt Nam",
             "khẳng định vai trò lãnh đạo của Đảng Cộng sản Việt Nam"),
            ("tư tưởng Hồ Chí Minh", "bắt nguồn từ", "chủ nghĩa Mác - Lênin",
             "tư tưởng Hồ Chí Minh còn bắt nguồn từ việc Hồ Chí Minh tiếp thu các giá trị truyền thống tốt đẹp của dân tộc và tinh hoa văn hóa nhân loại"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_62": {
        "entities": [
            ("chủ nghĩa yêu nước", "Khái niệm"),
            ("dân tộc Việt Nam", "Nhóm người"),
            ("Hồ Chí Minh", "Nhân vật"),
            ("chủ nghĩa Mác - Lênin", "Khái niệm"),
            ("Tuyên ngôn độc lập", "Tác phẩm"),
            ("Nước Việt Nam", "Địa danh"),
        ],
        "relations": [
            ("chủ nghĩa yêu nước", "thúc đẩy", "Hồ Chí Minh",
             "Chính chủ nghĩa yêu nước là nền tảng tư tưởng, điểm xuất phát và động lực thúc đẩy Hồ Chí Minh ra đi tìm đường cứu nước"),
            ("Hồ Chí Minh", "tìm thấy con đường cứu nước ở", "chủ nghĩa Mác - Lênin",
             "tìm thấy ở chủ nghĩa Mác ­ Lênin con đường cứu nước, cứu dân"),
            ("Hồ Chí Minh", "viết", "Tuyên ngôn độc lập",
             "Trong Tuyên ngôn độc lập, Hồ Chí Minh đã trịnh trọng tuyên bô với thế giới"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_146": {
        "entities": [
            ("Hồ Chí Minh", "Nhân vật"),
            ("độc lập dân tộc", "Khái niệm"),
            ("Cách mạng Tháng Tám", "Sự kiện"),
            ("Chính phủ Việt Nam Dân chủ Cộng hòa", "Tổ chức"),
            ("Việt Nam Dân chủ Cộng hòa", "Địa danh"),
        ],
        "relations": [
            ("Hồ Chí Minh", "bảo vệ", "độc lập dân tộc",
             "để bảo vệ nền độc lập thật sự mới giành được, Người đã cùng Chính phủ Việt Nam Dân chủ Cộng hòa sử dụng nhiều biện pháp"),
            ("Hồ Chí Minh", "lãnh đạo", "Chính phủ Việt Nam Dân chủ Cộng hòa",
             "Người đã cùng Chính phủ Việt Nam Dân chủ Cộng hòa sử dụng nhiều biện pháp"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_148": {
        "entities": [
            ("Hồ Chí Minh", "Nhân vật"),
            ("Việt Nam", "Địa danh"),
            ("độc lập dân tộc", "Khái niệm"),
            ("chủ nghĩa xã hội", "Khái niệm"),
            ("thống nhất và toàn vẹn lãnh thổ", "Khái niệm"),
            ("cách mạng giải phóng dân tộc", "Khái niệm"),
            ("cách mạng vô sản", "Khái niệm"),
            ("thực dân Pháp", "Tổ chức"),
        ],
        "relations": [
            ("độc lập dân tộc", "gắn liền với", "thống nhất và toàn vẹn lãnh thổ",
             "độc lập dân tộc gắn liền với thống nhất Tổ quốc, toàn vẹn lãnh thổ"),
            ("cách mạng giải phóng dân tộc", "đi theo", "cách mạng vô sản",
             "Cách mạng giải phóng dân tộc muôn thắng lợi phải đi theo con đường cách mạng vô sản"),
            ("thực dân Pháp", "xâm lược", "Việt Nam",
             "Từ khi thực dân Pháp tiến hành xâm lược và đặt ách thống trị nước ta"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_153": {
        "entities": [
            ("Mác", "Nhân vật"),
            ("Ph. Ăngghen", "Nhân vật"),
            ("Hồ Chí Minh", "Nhân vật"),
            ("cách mạng Việt Nam", "Khái niệm"),
            ("độc lập dân tộc", "Khái niệm"),
            ("chủ nghĩa xã hội", "Khái niệm"),
            ("Chánh cương vắn tắt của Đảng", "Tác phẩm"),
            ("Đảng", "Tổ chức"),
        ],
        "relations": [
            ("độc lập dân tộc", "gắn liền với", "chủ nghĩa xã hội",
             "Độc lập dân tộc gắn liền với chủ nghĩa xã hội"),
            ("Hồ Chí Minh", "khẳng định phương hướng", "cách mạng Việt Nam",
             "Trong Chánh cương vắn tắt của Đảng năm 1930, Hồ Chí Minh đã khẳng định phương hướng chiến lược cách mạng Việt Nam"),
            ("Hồ Chí Minh", "viết", "Chánh cương vắn tắt của Đảng",
             "Trong Chánh cương vắn tắt của Đảng năm 1930, Hồ Chí Minh đã khẳng định"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_222": {
        "entities": [
            ("Hồ Chí Minh", "Nhân vật"),
            ("chủ nghĩa Mác - Lênin", "Khái niệm"),
            ("giai cấp công nhân", "Nhóm người"),
            ("chủ nghĩa xã hội", "Khái niệm"),
            ("chủ nghĩa cộng sản", "Khái niệm"),
            ("độc lập dân tộc", "Khái niệm"),
        ],
        "relations": [
            ("Hồ Chí Minh", "khuyến khích học tập", "chủ nghĩa Mác - Lênin",
             "Người luôn nhắc nhở, khuyến khích, động viên mọi người phải không ngừng “học tập lập trường, quan điểm và phương pháp của chủ nghĩa Mác ­ Lênin”"),
            ("Hồ Chí Minh", "theo đuổi", "độc lập dân tộc",
             "Tự do cho đồng bào, độc lập cho Tổ quốc là mục đích của Hồ Chí Minh khi ra đi tìm đường cứu nước"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_223": {
        "entities": [
            ("Hồ Chí Minh", "Nhân vật"),
            ("Việt Nam Dân chủ Cộng hòa", "Tổ chức"),
            ("độc lập dân tộc", "Khái niệm"),
            ("chủ nghĩa xã hội", "Khái niệm"),
            ("Di chúc", "Tác phẩm"),
            ("Việt Nam", "Địa danh"),
        ],
        "relations": [
            ("độc lập dân tộc", "là điều kiện tiên quyết của", "chủ nghĩa xã hội",
             "độc lập dân tộc là điều kiện tiên quyết để thực hiện chủ nghĩa xã hội"),
            ("chủ nghĩa xã hội", "bảo đảm", "độc lập dân tộc",
             "chủ nghĩa xã hội là cơ sở bảo đảm vững chắc cho độc lập dân tộc trường tồn"),
            ("Hồ Chí Minh", "viết", "Di chúc",
             "Ngay cả điều mong muốn cuối cùng của Người trong Di chúc"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_302": {
        "entities": [
            ("Quốc hội khoá I", "Tổ chức"),
            ("Việt Nam Dân chủ Cộng hòa", "Tổ chức"),
            ("Hồ Chí Minh", "Nhân vật"),
            ("Chính phủ liên hiệp đầu tiên", "Tổ chức"),
            ("Hiến pháp", "Khái niệm"),
            ("pháp luật", "Khái niệm"),
        ],
        "relations": [
            ("Quốc hội khoá I", "họp", "Việt Nam Dân chủ Cộng hòa",
             "Ngày 2/3/1946, Quốc hội khoá I nước Việt Nam Dân chủ Cộng Hoà đã họp phiên đầu tiên"),
            ("Hồ Chí Minh", "được bầu làm", "Chính phủ liên hiệp đầu tiên",
             "Hồ Chí Minh được bầu làm Chủ tịch Chính phủ liên hiệp đầu tiên"),
            ("Nhà nước", "quản lý bằng", "Hiến pháp",
             "Nhà nước quản lý bằng bộ máy và bằng nhiều biện pháp khác nhau, nhưng quan trọng nhất là quản lý bằng Hiến pháp và bằng pháp luật nói chung"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_441": {
        "entities": [
            ("Hồ Chí Minh", "Nhân vật"),
            ("người cách mạng", "Nhóm người"),
            ("đạo đức cách mạng", "Khái niệm"),
            ("nhân dân", "Nhóm người"),
            ("cán bộ", "Nhóm người"),
            ("đảng viên", "Nhóm người"),
            ("Đạo đức cách mạng", "Tác phẩm"),
        ],
        "relations": [
            ("người cách mạng", "cần có", "đạo đức cách mạng",
             "Người cách mạng phải có đạo đức cách mạng làm nền tảng"),
            ("đạo đức cách mạng", "làm nền tảng cho", "nhiệm vụ cách mạng",
             "Người cách mạng phải có đạo đức cách mạng làm nền tảng, mới hoàn thành được nhiệm vụ cách mạng vẻ vang"),
            ("Hồ Chí Minh", "viết", "Đạo đức cách mạng",
             "Trong tác phẩm Đạo đức cách mạng (1958), Hồ Chí Minh viết"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_447": {
        "entities": [
            ("Hồ Chí Minh", "Nhân vật"),
            ("đức", "Khái niệm"),
            ("tài", "Khái niệm"),
            ("đạo đức cách mạng", "Khái niệm"),
            ("Trung với nước, hiếu với dân", "Quan điểm"),
            ("Việt Nam", "Địa danh"),
            ("phương Đông", "Địa danh"),
        ],
        "relations": [
            ("đức", "quan trọng hơn", "tài",
             "Trong đó, đức là gốc, là trước hết; tài là cực kỳ quan trọng"),
            ("Trung với nước, hiếu với dân", "là phẩm chất của", "đạo đức cách mạng",
             "Trung với nước, hiếu với dân là phẩm chất đạo đức bao trùm quan trọng nhất"),
            ("Hồ Chí Minh", "phát triển", "Trung với nước, hiếu với dân",
             "Phẩm chất này được Hồ Chí Minh sử dụng với những nội dung mới, rộng lớn"),
        ],
    },
    "GiaotrinhTTHCM_clean.pdf_chunk_467": {
        "entities": [
            ("Hồ Chí Minh", "Nhân vật"),
            ("các dân tộc phương Đông", "Nhóm người"),
            ("cán bộ cách mạng Việt Nam", "Nhóm người"),
            ("đạo đức cách mạng", "Khái niệm"),
            ("quần chúng", "Nhóm người"),
        ],
        "relations": [
            ("Hồ Chí Minh", "đào tạo", "cán bộ cách mạng Việt Nam",
             "Hồ Chí Minh đã đào tạo các thế hệ cán bộ cách mạng Việt Nam"),
            ("đạo đức cách mạng", "chú trọng", "đạo làm gương",
             "đạo đức cách mạng phải đặc biệt chú trọng “đạo làm gương”"),
            ("cán bộ cách mạng Việt Nam", "làm gương cho", "quần chúng",
             "Muốn hướng dẫn nhân dân, mình phải làm mực thước cho người ta bắt chước"),
        ],
    },
}


def main() -> None:
    chunks = {c["chunk_id"]: c for c in json.loads(CHUNKS.read_text(encoding="utf-8"))}
    missing = sorted(set(ANNOTATIONS) - set(chunks))
    if missing:
        raise SystemExit(f"Missing source chunks: {missing}")
    records = []
    for chunk_id, ann in ANNOTATIONS.items():
        c = chunks[chunk_id]
        records.append({
            "chunk_id": chunk_id,
            "doc_name": c["doc_name"],
            "pages": c.get("pages", []),
            "text": c["text"],
            "annotation_source": "independent_manual_annotation",
            "entities": [
                {"mention": m, "type": t} for m, t in ann["entities"]
            ],
            "relations": [
                {"head": h, "relation": r, "tail": t, "evidence": e}
                for h, r, t, e in ann["relations"]
            ],
        })
    output = {
        "schema_version": "ie-gold-v1",
        "title": "Independent entity-relation gold set",
        "source": "GiaotrinhTTHCM_clean.pdf",
        "independence_rule": "Annotations were written from source chunk text only; system extraction outputs were not used.",
        "annotation_policy": {
            "entity_match": "Exact mention string in the source chunk; aliases are not merged in v1.",
            "relation_match": "Head, relation label, and tail must match; evidence must be a direct substring or sentence-level support.",
            "relation_labels": "Human-readable labels are preserved; taxonomy mapping is a separate evaluation step.",
            "scope": "This is a stratified pilot set, not a complete annotation of all 524 chunks.",
        },
        "stats": {
            "annotated_chunks": len(records),
            "entities": sum(len(r["entities"]) for r in records),
            "relations": sum(len(r["relations"]) for r in records),
        },
        "records": records,
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output["stats"], ensure_ascii=False))


if __name__ == "__main__":
    main()
