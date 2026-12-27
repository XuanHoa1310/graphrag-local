"""Local web dashboard for the built GraphRAG project."""
from __future__ import annotations

import argparse
import json
import math
import pickle
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from pipeline_common import (
    CONFIG, PROJECT_DIR, core, ensure_ollama, load_embedding_model,
    release_memory,
)

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "dashboard" / "index.html"
PPR_INDEX = ROOT / "dashboard" / "ppr_test.html"
GRAPH_DIR = PROJECT_DIR / "graph_bfs"
ENGINE = None
LOCK = threading.Lock()
QUERY_LOCK = threading.Lock()

PPR_GRAPH = None
PPR_LOCK = threading.Lock()


def ppr_graph():
    """Tải đồ thị tri thức đã làm sạch (dùng cho pipeline PPR), chỉ tải một lần."""
    global PPR_GRAPH
    if PPR_GRAPH is None:
        with PPR_LOCK:
            if PPR_GRAPH is None:
                graph_path = GRAPH_DIR / "knowledge_graph_aligned.gpickle"
                if not graph_path.exists():
                    graph_path = GRAPH_DIR / "knowledge_graph.gpickle"
                with graph_path.open("rb") as stream:
                    PPR_GRAPH = pickle.load(stream)
    return PPR_GRAPH


def ppr_query(body):
    """Chạy toàn bộ pipeline PPR: trích xuất entity -> khớp mờ -> PPR -> lấy context -> sinh câu trả lời."""
    question = str(body.get("question", "")).strip()
    if not question:
        raise ValueError("Câu hỏi không được để trống.")
    top_k = max(1, min(20, int(body.get("top_k", 5))))
    max_chunks = max(1, min(20, int(body.get("max_chunks", 7))))

    with QUERY_LOCK:
        started = time.perf_counter()
        G = ppr_graph()

        try:
            extracted_entities = core.extract_entities_from_query(question)
        except Exception as exc:
            extracted_entities = []
            print(f"[-] Lỗi khi trích xuất thực thể: {exc}")

        try:
            matched_nodes = core.match_entities_to_graph(extracted_entities, G, threshold=85)
        except Exception as exc:
            matched_nodes = []
            print(f"[-] Lỗi khi khớp mờ thực thể với đồ thị: {exc}")

        try:
            ppr_top_nodes = core.ppr_graph_traversal(G, matched_nodes, top_k=top_k)
        except Exception as exc:
            ppr_top_nodes = []
            print(f"[-] Lỗi khi chạy PPR: {exc}")

        try:
            retrieved_chunks = core.retrieve_context_from_nodes(G, ppr_top_nodes)
        except Exception as exc:
            retrieved_chunks = []
            print(f"[-] Lỗi khi truy xuất nội dung văn bản: {exc}")

        used_chunks = retrieved_chunks[:max_chunks]
        try:
            generated_answer = core.generate_answer_with_context(question, used_chunks)
        except Exception as exc:
            generated_answer = "Dữ liệu hiện tại của hệ thống không đủ thông tin để trả lời câu hỏi này."
            print(f"[-] Lỗi khi sinh câu trả lời: {exc}")

        return {
            "question": question,
            "extracted_entities": extracted_entities,
            "matched_nodes": matched_nodes,
            "ppr_top_nodes": [[node, score] for node, score in ppr_top_nodes],
            "retrieved_chunks": retrieved_chunks,
            "used_chunks_count": len(used_chunks),
            "generated_answer": generated_answer,
            "elapsed": round(time.perf_counter() - started, 1),
        }


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def engine():
    global ENGINE
    if ENGINE is None:
        with LOCK:
            if ENGINE is None:
                config = CONFIG
                if (PROJECT_DIR / "revision.json").is_file():
                    from model_policy import runtime_model_config
                    config = runtime_model_config(PROJECT_DIR, CONFIG)
                ENGINE = core.load_pipeline_engine(str(PROJECT_DIR), load_embedding_model(config))
    return ENGINE


def status():
    report = load_json(PROJECT_DIR / "intermediate" / "graph_report.json", {})
    hierarchy = load_json(GRAPH_DIR / "hierarchy.json", {})
    chunks = load_json(GRAPH_DIR / "chunks.json", [])
    graph_file = GRAPH_DIR / "knowledge_graph.gpickle"
    communities = [item for item in hierarchy.values() if int(item.get("level", 0)) > 0]
    return {"model": CONFIG["model"], "nodes": report.get("nodes", 0),
            "edges": report.get("edges", 0), "chunks": len(chunks),
            "communities": len(communities), "ready": graph_file.exists(),
            "built_at": datetime.fromtimestamp(graph_file.stat().st_mtime).isoformat() if graph_file.exists() else None}


def edge_payload(subject, obj, key, data, traversal=None, graph_present=True):
    """Expose stored provenance without borrowing source fields from another edge."""
    data = data or {}
    traversal = traversal or {}
    return {"source": subject, "target": obj, "subject": subject, "object": obj,
            "edge_key": key, "edge_id": data.get("edge_id", data.get("id")),
            "relation": data.get("relation"), "predicate": data.get("predicate"),
            "chunk_id": data.get("source_chunk", data.get("chunk_id")),
            "pages": data.get("pages"), "evidence": data.get("evidence"),
            "traversal_from": traversal.get("traversal_from"),
            "traversal_to": traversal.get("traversal_to"), "graph_present": graph_present}


def overview():
    with (GRAPH_DIR / "knowledge_graph.gpickle").open("rb") as stream:
        graph = pickle.load(stream)
    ranked = sorted(graph.degree, key=lambda item: -item[1])[:9]
    names = {name for name, _ in ranked}
    nodes = [{"id": name, "label": name, "type": graph.nodes[name].get("type", "Khái niệm"),
              "seed": index == 0} for index, (name, _) in enumerate(ranked)]
    edges = [edge_payload(subject, obj, key, data)
             for subject, obj, key, data in graph.edges(keys=True, data=True)
             if subject in names and obj in names]
    return {"nodes": nodes, "edges": edges[:16], "paths": []}


def graph_data(rag, retrieval, limit=18):
    facts = retrieval.get("facts", [])[:limit]
    seeds = set(retrieval.get("seeds", []))
    names, edges, paths, seen = set(seeds), [], [], {}
    for fact in facts:
        names.update(fact.get("path", []))
        names.update((fact.get("subject"), fact.get("object")))
        path_edges = []
        for item in fact.get("path_edges", []):
            sig = (item["subject"], item["object"], item.get("edge_key"))
            # A missing key must not select an arbitrary parallel edge.
            data = rag.G.get_edge_data(*sig) if sig[2] is not None else None
            record = edge_payload(*sig, data if data is not None else item,
                                  traversal=item, graph_present=data is not None)
            path_edges.append(record)
            names.update(sig[:2])
            if data is None:
                continue
            if sig not in seen:
                seen[sig] = len(edges)
                edges.append(dict(record, traversals=[]))
            direction = {"from": record["traversal_from"], "to": record["traversal_to"]}
            if direction not in edges[seen[sig]]["traversals"]:
                edges[seen[sig]]["traversals"].append(direction)
        paths.append({"hop": fact.get("hop"), "nodes": fact.get("path", []),
                      "relation": fact.get("relation"),
                      "pages": core.page_label(fact["pages"]) if fact.get("pages") is not None else None,
                      "chunk_id": fact.get("chunk_id"), "edges": path_edges})
    nodes = [{"id": n, "label": n, "type": rag.G.nodes[n].get("type", "Khái niệm"), "seed": n in seeds}
             for n in sorted(x for x in names if x in rag.G)]
    return {"nodes": nodes, "edges": edges, "paths": paths}


def numeric_score(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def passage_payload(passage, retrieval, result, has_reranker=False):
    claims = [claim for claim in result.get("claims", [])
              if claim.get("chunk_id") == passage.get("chunk_id")]
    score = numeric_score(passage.get("score"))
    if has_reranker:
        kind = "reranker_relevance" if score is not None else None
    elif passage.get("chunk_id") in retrieval.get("dense_ids", []):
        kind = "cosine_similarity" if score is not None else None
    else:
        # Core uses zero as a placeholder for chunks outside dense results.
        score, kind = None, None
    displayed = next((claim for claim in claims if claim.get("quote")), claims[0] if claims else {})
    quote_match = numeric_score(displayed.get("match"))
    verdicts = {claim.get("verdict") for claim in claims}
    verdict = next(iter(verdicts)) if len(verdicts) == 1 else None
    return {"text": displayed.get("quote") or passage.get("text", ""),
            "page": core.page_label(passage.get("pages", [])), "chunk_id": passage.get("chunk_id"),
            "retrieval_score": score, "score_kind": kind,
            "quote_match": quote_match, "verification_verdict": verdict,
            "verifications": [{"quote": claim.get("quote"), "quote_match": numeric_score(claim.get("match")),
                               "verdict": claim.get("verdict")} for claim in claims],
            "verified": bool(claims) and verdict == "SUPPORTED",
            "score": score, "match": quote_match}


def query(body, answer_requested=True):
    from query_trace import emit as trace_emit, enabled as trace_enabled
    global ENGINE
    question = str(body.get("question", "")).strip()
    if not question: raise ValueError("Câu hỏi không được để trống.")
    with QUERY_LOCK:
        started = time.perf_counter(); sources = max(3, min(10, int(body.get("sources", 6))))
        rag = engine()
        retrieval = rag.retrieve(question, k_final=sources)
        if trace_enabled():
            trace_emit("dashboard.before_sort", passages=retrieval.get("passages", []))
        retrieval["passages"] = sorted(
            retrieval.get("passages", []),
            key=lambda passage: float(passage["score"]) if passage.get("score") is not None else -1.0,
            reverse=True,
        )
        for index, passage in enumerate(retrieval["passages"], start=1):
            passage["n"] = index
        graph = graph_data(rag, retrieval)
        if trace_enabled():
            trace_emit("dashboard.after_sort", passages=retrieval.get("passages", []))
        if answer_requested:
            rag.embed = None; ENGINE = None; release_memory(); ensure_ollama()
            result = rag.answer(question, ret=retrieval, model=CONFIG["model"], judge_model=CONFIG["model"])
        else:
            result = {"answer": "", "abstained": retrieval.get("abstain", False),
                      "abstain_reason": retrieval.get("abstain_reason", ""), "claims": []}
        passages = [passage_payload(p, retrieval, result, has_reranker=rag.reranker is not None)
                    for p in retrieval.get("passages", [])]
        if trace_enabled():
            trace_emit("dashboard.final", answer=result.get("answer"), claims=result.get("claims", []),
                       dropped=result.get("dropped", []), passages=passages)
        return {"answer": result.get("answer", ""), "abstained": result.get("abstained", False),
                "reason": result.get("abstain_reason", ""), "claims": result.get("claims", []),
                "passages": passages, "graph": graph,
                "answered_at": datetime.now().isoformat(timespec="seconds"),
                "diagnostics": {"route": retrieval.get("route"), "dense": retrieval.get("dense_relevance"),
                                "report": retrieval.get("report_relevance"), "threshold": retrieval.get("relevance_threshold"),
                                "sources": len(passages), "verified": len(result.get("claims", [])),
                                "elapsed": round(time.perf_counter() - started, 1)}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): print(f"[{self.log_date_time_string()}] {fmt % args}")
    def json(self, data, code=200):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8"); self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status": return self.json(status())
        if path == "/api/overview": return self.json(overview())
        if path in ("/ppr", "/ppr.html", "/ppr_test.html"):
            raw = PPR_INDEX.read_bytes(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw))); self.end_headers(); return self.wfile.write(raw)
        if path not in ("/", "/index.html"): return self.send_error(404)
        raw = INDEX.read_bytes(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/query", "/api/retrieve", "/api/ppr_query"): return self.send_error(404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            if path == "/api/ppr_query":
                self.json(ppr_query(body))
            else:
                self.json(query(body, answer_requested=path == "/api/query"))
        except ValueError as exc: self.json({"error": str(exc)}, 400)
        except Exception as exc: self.json({"error": str(exc), "type": type(exc).__name__}, 500)


def main(argv=None):
    global PROJECT_DIR, GRAPH_DIR, CONFIG, ENGINE
    parser = argparse.ArgumentParser(); parser.add_argument("--host", default="127.0.0.1"); parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--revision-root")
    args = parser.parse_args(argv)
    if args.revision_root is not None:
        from revision_pipeline import selected_runtime_root, runtime_config
        PROJECT_DIR = selected_runtime_root(args.revision_root)
        GRAPH_DIR = PROJECT_DIR / "graph_bfs"
        CONFIG = runtime_config(PROJECT_DIR)
        ENGINE = None
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"GraphRAG dashboard: http://{args.host}:{args.port}"); print("Nhấn Ctrl+C để dừng.")
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == "__main__": main()
