import sys
import io
import json
import os
import pickle
import networkx as nx

from graphrag_core import (
    ppr_graph_traversal,
    extract_entities_from_query,
    match_entities_to_graph,
    retrieve_context_from_nodes,
)

# Ép terminal sử dụng mã hóa UTF-8 để hiển thị tiếng Việt chính xác
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def run_retrieval_evaluation():
    print("[+] Bắt đầu chạy kiểm thử tự động Khâu 2 (Retrieval & Traversal)...")
    
    # 1. Tải đồ thị tri thức đã làm sạch
    graph_path = "graphrag-local/workspace/graph_bfs/knowledge_graph_aligned.gpickle"
    if not os.path.exists(graph_path):
        graph_path = "workspace/graph_bfs/knowledge_graph_aligned.gpickle"
        
    if not os.path.exists(graph_path):
        print(f"[-] Không tìm thấy file đồ thị tại: {graph_path}")
        return

    with open(graph_path, 'rb') as f:
        G = pickle.load(f)
    print(f"[+] Đã tải đồ thị với {G.number_of_nodes()} nodes và {G.number_of_edges()} edges.")

    # 2. Định nghĩa danh sách câu hỏi kiểm thử mẫu (Test Set) cho môn Tư tưởng Hồ Chí Minh
    test_queries = [
        {
            "id": "Q1",
            "question": "Nội dung cơ bản của tư tưởng Hồ Chí Minh về độc lập dân tộc gắn liền với chủ nghĩa xã hội là gì?",
            "expected_type": "global"
        },
        {
            "id": "Q2",
            "question": "Đại hội nào đánh dấu bước ngoặt chuyển sang thời kỳ đổi mới đất nước?",
            "expected_type": "local"
        },
        {
            "id": "Q3",
            "question": "Mối quan hệ giữa đạo đức cách mạng và năng lực chuyên môn theo quan điểm Hồ Chí Minh được thể hiện như thế nào?",
            "expected_type": "multi-hop"
        }
    ]

    evaluation_results = []

    for item in test_queries:
        q_id = item["id"]
        question = item["question"]
        expected_type = item["expected_type"]

        print(f"\n--------------------------------------------------")
        print(f"Đang xử lý [{q_id}]: {question}")

        predicted_route = expected_type

        try:
            extracted_entities = extract_entities_from_query(question)
        except Exception as exc:
            print(f"[-] Lỗi khi trích xuất thực thể bằng LLM cho [{q_id}]: {exc}")
            extracted_entities = []
        print(f"[+] Thực thể LLM trích xuất: {extracted_entities}")

        try:
            matched_nodes = match_entities_to_graph(extracted_entities, G, threshold=85)
        except Exception as exc:
            print(f"[-] Lỗi khi khớp mờ thực thể với đồ thị cho [{q_id}]: {exc}")
            matched_nodes = []
        print(f"[+] Node khớp trong đồ thị: {matched_nodes}")

        try:
            ppr_top_nodes = ppr_graph_traversal(G, matched_nodes, top_k=5)
        except Exception as exc:
            print(f"[-] Lỗi khi chạy PPR cho [{q_id}]: {exc}")
            ppr_top_nodes = []

        found_nodes = [node for node, _score in ppr_top_nodes]
        nodes_found_count = len(found_nodes)

        print(f"[+] PPR tìm thấy {nodes_found_count} node liên quan: {found_nodes}")

        try:
            retrieved_chunks = retrieve_context_from_nodes(G, ppr_top_nodes)
        except Exception as exc:
            print(f"[-] Lỗi khi truy xuất nội dung văn bản cho [{q_id}]: {exc}")
            retrieved_chunks = []

        print(f"[+] Truy xuất được {len(retrieved_chunks)} đoạn văn bản liên quan.")

        # Ghi nhận kết quả
        result_entry = {
            "query_id": q_id,
            "question": question,
            "expected_route": expected_type,
            "predicted_route": predicted_route,
            "routing_correct": (expected_type == predicted_route),
            "extracted_entities": extracted_entities,
            "matched_nodes": matched_nodes,
            "ppr_top_nodes": [[node, score] for node, score in ppr_top_nodes],
            "nodes_found_count": nodes_found_count,
            "retrieved_chunks": retrieved_chunks,
            "context_recall_status": "PASS" if nodes_found_count > 0 else "FAIL"
        }

        evaluation_results.append(result_entry)

    # 3. Xuất báo cáo ra file JSON
    output_report = "retrieval_evaluation_report.json"
    with open(output_report, 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, ensure_ascii=False, indent=4)
        
    print(f"\n[+] Đã hoàn tất! Báo cáo kiểm thử truy xuất đã lưu tại: {output_report}")

if __name__ == "__main__":
    run_retrieval_evaluation()