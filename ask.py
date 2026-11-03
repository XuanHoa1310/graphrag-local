"""Step 09: query the local GraphRAG engine and render its BFS subgraph."""
import argparse
import json

from pipeline_common import CONFIG, GRAPH_DIR, PROJECT_DIR, core, ensure_ollama, load_embedding_model
from visualize_graph import make_network


def show_query_graph(engine, retrieval, max_edges=20, output_dir=None):
    selected = retrieval.get("facts", [])[:max_edges]
    nodes = set(retrieval.get("seeds", []))
    edges, seen = [], set()
    for fact in selected:
        nodes.update(fact.get("path", []))
        nodes.update([fact["subject"], fact["object"]])
        for edge in fact.get("path_edges", []):
            subject, obj, key = edge["subject"], edge["object"], edge["edge_key"]
            data = engine.G.get_edge_data(subject, obj, key)
            signature = (subject, obj, key)
            if data is not None and signature not in seen:
                seen.add(signature)
                edges.append((subject, obj, data))
    if nodes:
        directory = GRAPH_DIR if output_dir is None else output_dir
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / "last_query_bfs.html"
        make_network(engine.G, nodes, edges, output, "520px")
        print(f"Đồ thị BFS: {output}")
    else:
        print("Không có node BFS để hiển thị.")
    print("BFS seeds:", retrieval.get("seeds", []))
    for fact in selected:
        print(f"hop={fact['hop']} | {' -> '.join(fact['path'])} | "
              f"{fact['relation']} | {core.page_label(fact['pages'])}")


def ask(question: str, revision_root=None):
    project_dir, config = PROJECT_DIR, CONFIG
    if revision_root is not None:
        from revision_pipeline import selected_runtime_root, runtime_config
        project_dir = selected_runtime_root(revision_root)
        config = runtime_config(project_dir)
        from model_policy import runtime_model_config
        config = runtime_model_config(project_dir, config)
    embed_model = load_embedding_model(config)
    engine = core.load_pipeline_engine(str(project_dir), embed_model)
    ensure_ollama()
    retrieval = engine.retrieve_with_global_points(question, model=config["model"])
    print("ROUTE:", retrieval["route"], "| community levels:", retrieval["community_levels"],
          "| dense relevance:", round(retrieval["dense_relevance"], 3),
          "| report relevance:", round(retrieval["report_relevance"], 3),
          "| threshold:", retrieval["relevance_threshold"], "| abstain:", retrieval["abstain"])
    if retrieval["abstain"]:
        print("LÝ DO RETRIEVAL:", retrieval.get("abstain_reason", "không đủ bằng chứng"))
    for point in retrieval.get("global_points", []):
        print("POINT:", point)
    result = engine.answer(question, ret=retrieval, model=config["model"],
                           judge_model=config["model"])
    print("\nTRẢ LỜI:")
    print(result.get("answer"))
    print("\nNGUỒN ĐÃ KIỂM CHỨNG:")
    if result.get("claims"):
        for claim in result["claims"]:
            print(json.dumps({"page": core.page_label(claim.get("pages", [])),
                              "chunk_id": claim.get("chunk_id"), "quote": claim.get("quote"),
                              "match": claim.get("match"), "verdict": claim.get("verdict")},
                             ensure_ascii=False))
    else:
        print("Không có claim nào vượt qua kiểm chứng.")
    if result.get("dropped"):
        print("\nCLAIMS BỊ LOẠI:")
        for dropped in result["dropped"]:
            print(json.dumps({"text": dropped.get("text"), "passage": dropped.get("passage"),
                              "match": dropped.get("match"), "reason": dropped.get("reason")},
                             ensure_ascii=False))
    print("\nĐỒ THỊ CON ĐƯỜNG BFS:")
    show_query_graph(engine, retrieval, output_dir=None if revision_root is None else project_dir / "query_outputs")
    return result, retrieval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+", help="Câu hỏi tiếng Việt")
    parser.add_argument("--revision-root")
    args = parser.parse_args()
    ask(" ".join(args.question), revision_root=args.revision_root)


if __name__ == "__main__":
    main()
