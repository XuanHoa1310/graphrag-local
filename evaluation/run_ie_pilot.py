"""Run a non-destructive IE pilot on selected independent-gold chunks."""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_archive"))
import graphrag_core as core

CHUNKS = ROOT / "workspace" / "graph_bfs" / "chunks.json"
GOLD = ROOT / "evaluation" / "ie_gold_v1.json"
OUT = ROOT / "evaluation" / "ie_pilot_v4_sentence.jsonl"


def main() -> None:
    all_chunks = {c["chunk_id"]: c for c in json.loads(CHUNKS.read_text(encoding="utf-8"))}
    gold = json.loads(GOLD.read_text(encoding="utf-8"))["records"]
    selected = gold[:12]
    total = len(selected)
    missing = [r["chunk_id"] for r in selected if r["chunk_id"] not in all_chunks]
    if missing:
        raise SystemExit(f"Missing chunks: {missing}")

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    model = config["model"]
    retries = int(config.get("extraction_max_retries", 2))
    started = time.time()
    with OUT.open("w", encoding="utf-8") as stream:
        for i, row in enumerate(selected, 1):
            chunk = all_chunks[row["chunk_id"]]
            raw, status = core.extract_triples_windows(
                chunk["text"], model=model, width=2, stride=1,
                max_retries=retries,
            )
            kept, rejected = core.validate_triples(raw, chunk)
            record = {
                "chunk_id": chunk["chunk_id"], "status": status,
                "raw_count": len(raw), "triples": kept,
                "rejected": dict(rejected), "pass": "ie_pilot_v4_sentence",
                "width": 2, "stride": 1,
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[{i}/{total}] {chunk['chunk_id']} | {status} | raw={len(raw)} kept={len(kept)} | {time.time()-started:.1f}s", flush=True)
    counts = Counter(r["status"] for r in [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()])
    print(f"DONE chunks={total} output={OUT.relative_to(ROOT)} status={dict(counts)} elapsed={time.time()-started:.1f}s")


if __name__ == "__main__":
    main()
