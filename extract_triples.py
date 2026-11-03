"""Step 03: first-pass triple extraction with resumable JSONL checkpoints."""
from collections import Counter
import json

from pipeline_common import (
    CONFIG, INTERMEDIATE_DIR, core, ensure_ollama, extraction_checkpoint,
    load_build_context, load_json, memory_report, ram_guard, save_json,
)


def load_checkpoint(path):
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    done[record["chunk_id"]] = record
    return done


def main() -> None:
    ensure_ollama()
    chunks = load_json(INTERMEDIATE_DIR / "chunks.json")
    context = load_build_context()
    checkpoint = extraction_checkpoint(context["signature"])
    done = load_checkpoint(checkpoint)
    with checkpoint.open("a", encoding="utf-8") as output:
        for index, chunk in enumerate(chunks):
            previous = done.get(chunk["chunk_id"])
            if previous and previous.get("status") != "invalid":
                continue
            ram_guard()
            raw, status = core.extract_triples(
                chunk["text"], model=CONFIG["model"],
                max_retries=int(CONFIG["extraction_max_retries"]),
            )
            kept, rejected = core.validate_triples(raw, chunk)
            record = {"chunk_id": chunk["chunk_id"], "status": status,
                      "raw_count": len(raw), "triples": kept, "rejected": dict(rejected)}
            done[chunk["chunk_id"]] = record
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            if (index + 1) % 5 == 0:
                verified = sum(len(item["triples"]) for item in done.values())
                print(f"{index + 1}/{len(chunks)} | verified triples: {verified}")
                memory_report("Extraction")
    missing = [chunk["chunk_id"] for chunk in chunks if chunk["chunk_id"] not in done]
    invalid = [chunk_id for chunk_id, record in done.items() if record.get("status") == "invalid"]
    if missing:
        raise RuntimeError(f"Thiếu checkpoint cho {len(missing)} chunk: {missing[:5]}")
    if invalid:
        raise RuntimeError(f"Còn {len(invalid)} chunk parse invalid: {invalid[:10]}. Chạy lại bước 03.")
    statuses = Counter(done[chunk["chunk_id"]]["status"] for chunk in chunks)
    summary = {"checkpoint": str(checkpoint), "statuses": dict(statuses),
               "verified_triples": sum(len(done[c["chunk_id"]]["triples"]) for c in chunks)}
    save_json(INTERMEDIATE_DIR / "extraction_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
