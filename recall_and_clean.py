"""Step 04: recall empty chunks, then reclean all verified triples."""
from collections import Counter

from pipeline_common import (
    CONFIG, INTERMEDIATE_DIR, core, ensure_ollama, extraction_checkpoint,
    load_build_context, load_json, ram_guard, recall_checkpoint, save_json,
)
from extract_triples import load_checkpoint


def main() -> None:
    ensure_ollama()
    chunks = load_json(INTERMEDIATE_DIR / "chunks.json")
    context = load_build_context()
    done = load_checkpoint(extraction_checkpoint(context["signature"]))
    if any(chunk["chunk_id"] not in done for chunk in chunks):
        raise RuntimeError("Bước 03 chưa hoàn tất cho tất cả chunks.")
    invalid = [chunk_id for chunk_id, record in done.items()
               if record.get("status") == "invalid"]
    if invalid:
        raise RuntimeError(f"Bước 03 còn {len(invalid)} chunk invalid; hãy chạy lại bước 03.")
    recall = core.run_recall_pass(
        chunks, done, str(recall_checkpoint(context["signature"])), guard=ram_guard,
        model=CONFIG["model"], width=int(CONFIG["recall_window"]),
        stride=int(CONFIG["recall_stride"]),
    )
    pass1 = [triple for chunk in chunks for triple in done[chunk["chunk_id"]]["triples"]]
    pass2 = [triple for record in recall.values() for triple in record["triples"]]
    triples, dropped = core.reclean_triples(pass1 + pass2)
    save_json(INTERMEDIATE_DIR / "triples.json", triples, indent=None)
    save_json(INTERMEDIATE_DIR / "recall_summary.json", {
        "pass1": len(pass1), "pass2": len(pass2), "after_reclean": len(triples),
        "dropped": dict(dropped),
        "statuses": dict(Counter(record["status"] for record in recall.values())),
    })
    print(f"lượt 1: {len(pass1)} triple | lượt 2: +{len(pass2)} | "
          f"sau làm sạch lại: {len(triples)} | đã loại: {dict(dropped)}")


if __name__ == "__main__":
    main()
