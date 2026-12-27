"""Recall pass 3: trích triple cho các chunk vẫn chưa có triple nào sau lượt 1 và 2.

Dùng cửa sổ 1 câu (width=1, stride=1) với prompt recall hiện có trong _archive/graphrag_core.py.
Ghi checkpoint mới `workspace/checkpoints/recall_w1_<signature>.jsonl` để `convert_to_neo4j.py`
tự đọc (glob `recall_*.jsonl`). Chạy lại được: chunk đã có trong checkpoint sẽ được bỏ qua.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "_archive"))
import graphrag_core as core  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

CHECKPOINT_DIR = ROOT / "workspace" / "checkpoints"
CHUNKS_PATH = ROOT / "workspace" / "graph_bfs" / "chunks.json"
CONFIG_PATH = ROOT / "config.json"


def load_jsonl(path: Path) -> list:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_checkpoint(path: Path) -> dict:
    done = {}
    if path.exists():
        for record in load_jsonl(path):
            done[record["chunk_id"]] = record
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="chỉ chạy N chunk đầu (0 = tất cả)")
    parser.add_argument("--only", choices=("empty", "never_recalled", "all"), default="all",
                        help="empty: LLM trả rỗng cả 2 lượt; never_recalled: lượt 1 ok nhưng bị loại hết, chưa từng recall; all: mọi chunk chưa có triple")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--min-free-gb", type=float, default=None)
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    model = config["model"]
    max_retries = int(config.get("extraction_max_retries", 2))
    min_free_gb = float(config.get("min_free_gb", 1.5) if args.min_free_gb is None else args.min_free_gb)
    width = int(config.get("recall_window", 2) if args.width is None else args.width)
    stride = int(config.get("recall_stride", 2) if args.stride is None else args.stride)

    extraction_paths = sorted(CHECKPOINT_DIR.glob("extraction_*.jsonl"))
    if len(extraction_paths) != 1:
        raise SystemExit(f"Cần đúng 1 file extraction_*.jsonl, thấy {len(extraction_paths)}")
    signature = extraction_paths[0].stem.split("_", 1)[1]
    recall_path = CHECKPOINT_DIR / f"recall_{signature}.jsonl"
    out_path = CHECKPOINT_DIR / f"recall_w{width}_{signature}.jsonl"

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    pass1 = load_checkpoint(extraction_paths[0])
    pass2 = load_checkpoint(recall_path)
    done = {}
    for extra in sorted(CHECKPOINT_DIR.glob(f"recall_w*_{signature}.jsonl")):
        done.update(load_checkpoint(extra))

    def has_triple(chunk_id: str) -> bool:
        return bool(pass1.get(chunk_id, {}).get("triples")
                    or pass2.get(chunk_id, {}).get("triples")
                    or done.get(chunk_id, {}).get("triples"))

    todo = []
    for chunk in chunks:
        cid = chunk["chunk_id"]
        if has_triple(cid):
            continue
        if args.only == "empty":
            status1 = pass1.get(cid, {}).get("status")
            status2 = pass2.get(cid, {}).get("status")
            if status1 != "empty" or status2 != "empty":
                continue
        elif args.only == "never_recalled":
            if pass1.get(cid, {}).get("status") != "ok" or cid in pass2:
                continue
        if cid in done and done[cid].get("status") != "invalid":
            continue
        todo.append(chunk)

    if args.limit:
        todo = todo[: args.limit]

    print(f"signature: {signature}")
    print(f"chunk chưa có triple: {sum(1 for c in chunks if not has_triple(c['chunk_id']))} | "
          f"cần chạy ({args.only}): {len(todo)} | checkpoint: {out_path.name}", flush=True)

    import psutil
    started = time.time()
    with out_path.open("a", encoding="utf-8") as out:
        for i, chunk in enumerate(todo, 1):
            if psutil.virtual_memory().available < min_free_gb * 2**30:
                raise MemoryError("RAM trống dưới ngưỡng, checkpoint đã lưu; chạy lại để tiếp tục.")
            t0 = time.time()
            raw, status = core.extract_triples_windows(
                chunk["text"], model=model, width=width, stride=stride,
                max_retries=max_retries)
            kept, rejected = core.validate_triples(raw, chunk)
            record = {"chunk_id": chunk["chunk_id"], "status": status, "raw_count": len(raw),
                      "triples": kept, "rejected": dict(rejected), "pass": f"recall_w{width}",
                      "width": width, "stride": stride}
            done[chunk["chunk_id"]] = record
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(todo)}] {chunk['chunk_id']} | {status} | raw={len(raw)} kept={len(kept)} "
                  f"| {time.time() - t0:.1f}s | tổng kept mới: {sum(len(r['triples']) for r in done.values())}",
                  flush=True)

    kept_total = sum(len(r["triples"]) for r in done.values())
    statuses = Counter(r["status"] for r in done.values())
    print(f"xong: {len(todo)} chunk | kept mới: {kept_total} | status: {dict(statuses)} "
          f"| {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
