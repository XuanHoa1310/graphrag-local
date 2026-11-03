"""Report which local GraphRAG build stages are complete."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pipeline_common import CHROMA_DIR, GRAPH_DIR, INTERMEDIATE_DIR, load_build_context

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def jsonl_count(path: Path) -> int:
    if not nonempty(path):
        return 0
    with path.open(encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


def main() -> int:
    try:
        context = load_build_context()
    except FileNotFoundError:
        context = {}
    signature = context.get("signature", "")
    expected_chunks = int(context.get("chunks", 0))
    extraction = INTERMEDIATE_DIR.parent / "checkpoints" / f"extraction_{signature}.jsonl"
    recall = INTERMEDIATE_DIR.parent / "checkpoints" / f"recall_{signature}.jsonl"
    stages = [
        (1, "Chuẩn bị", nonempty(INTERMEDIATE_DIR.parent / "source" / "GiaotrinhTTHCM_clean.pdf")),
        (2, "Làm sạch và chunk PDF", nonempty(INTERMEDIATE_DIR / "chunks.json")),
        (3, "Trích xuất triple", expected_chunks > 0 and jsonl_count(extraction) >= expected_chunks),
        (4, "Recall và làm sạch triple", nonempty(INTERMEDIATE_DIR / "triples.json")),
        (5, "Dựng knowledge graph", nonempty(INTERMEDIATE_DIR / "knowledge_graph_stage.gpickle")),
        (6, "Hierarchy và community reports", nonempty(INTERMEDIATE_DIR / "community_reports.json")),
        (7, "Embedding và Chroma index", nonempty(GRAPH_DIR / "knowledge_graph.gpickle") and
             CHROMA_DIR.is_dir() and any(CHROMA_DIR.iterdir())),
        (8, "Đồ thị tổng quát HTML", nonempty(GRAPH_DIR / "knowledge_graph_overview.html")),
    ]
    print(f"Build signature: {signature or '(chưa có)'}")
    print(f"Chunks: {expected_chunks or 0}")
    if signature:
        print(f"Extraction checkpoint: {jsonl_count(extraction)}/{expected_chunks}")
        print(f"Recall checkpoint records: {jsonl_count(recall)}")
    for number, name, complete in stages:
        print(f"[{'OK' if complete else '--'}] Bước {number}: {name}")
    completed = sum(1 for _, _, complete in stages if complete)
    print(f"Hoàn thành: {completed}/{len(stages)} bước build")
    ready = all(complete for _, _, complete in stages[:7])
    print("Sẵn sàng hỏi đáp:" + (" CÓ" if ready else " CHƯA"))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
