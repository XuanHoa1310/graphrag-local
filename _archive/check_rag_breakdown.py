import sys
import io
import os
import re
import argparse
import pickle

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from graphrag_core import (
    extract_entities_from_query,
    match_entities_to_graph,
    ppr_graph_traversal,
    retrieve_context_from_nodes,
    generate_answer_with_context,
)

MATCH_THRESHOLD = 85
MAX_GENERATION_CHUNKS = 7


def load_graph():
    graph_path = "graphrag-local/workspace/graph_bfs/knowledge_graph_aligned.gpickle"
    if not os.path.exists(graph_path):
        graph_path = "workspace/graph_bfs/knowledge_graph_aligned.gpickle"
    if not os.path.exists(graph_path):
        print(f"[-] Không tìm thấy file đồ thị tại: {graph_path}")
        return None
    with open(graph_path, 'rb') as f:
        G = pickle.load(f)
    print(f"[+] Đã tải đồ thị với {G.number_of_nodes()} nodes và {G.number_of_edges()} edges.")
    return G


def auto_detect_keywords(question: str) -> list:
    """Tự động nhận diện các mốc thời gian (ngày/tháng/năm) trong câu hỏi để làm từ khóa kiểm tra."""
    patterns = re.findall(r"\d{1,2}/\d{1,2}/\d{2,4}|\d{4}", question)
    return sorted(set(patterns))


def step1_extract_entities(question: str) -> list:
    print("\n" + "-" * 70)
    print("[BƯỚC 1] Trích xuất thực thể bằng LLM (extract_entities_from_query)")
    print("-" * 70)
    try:
        extracted_entities = extract_entities_from_query(question)
    except Exception as exc:
        print(f"  [-] Lỗi khi gọi LLM trích xuất thực thể: {exc}")
        return []

    if extracted_entities:
        for e in extracted_entities:
            print(f"  - {e}")
    else:
        print("  [!] CẢNH BÁO: LLM không trích xuất được thực thể nào từ câu hỏi.")
    return extracted_entities


def step2_fuzzy_match(extracted_entities: list, G, threshold: int = MATCH_THRESHOLD) -> list:
    print("\n" + "-" * 70)
    print(f"[BƯỚC 2] Khớp mờ với đồ thị (fuzz.token_set_ratio, threshold={threshold})")
    print("-" * 70)

    from rapidfuzz import process, fuzz
    graph_nodes = list(G.nodes())

    if not extracted_entities:
        print("  [!] Không có entity nào để khớp (Bước 1 không có kết quả).")
    else:
        for entity in extracted_entities:
            if not entity:
                continue
            try:
                match = process.extractOne(entity, graph_nodes, scorer=fuzz.token_set_ratio)
            except Exception as exc:
                print(f"  - '{entity}' -> Lỗi khi khớp mờ: {exc}")
                continue
            if match is None:
                print(f"  - '{entity}' -> Không tìm được node gần đúng nào trong đồ thị.")
                continue
            node_name, score, _idx = match
            status = "OK" if score >= threshold else "LOẠI (dưới ngưỡng)"
            print(f"  - '{entity}' -> '{node_name}'  (score={score:.1f})  [{status}]")

    try:
        matched_nodes = match_entities_to_graph(extracted_entities, G, threshold=threshold)
    except Exception as exc:
        print(f"  [-] Lỗi khi gọi match_entities_to_graph: {exc}")
        matched_nodes = []

    print(f"\n  => matched_nodes (node mồi cho PPR): {matched_nodes}")
    if not matched_nodes:
        print("  [!] CẢNH BÁO: Không có node nào khớp đủ ngưỡng. PPR sẽ không có seed để chạy.")
    return matched_nodes


def step3_ppr_traversal(matched_nodes: list, G, top_k: int = 5) -> list:
    print("\n" + "-" * 70)
    print(f"[BƯỚC 3] Duyệt đồ thị bằng Personalized PageRank (ppr_graph_traversal, top_k={top_k})")
    print("-" * 70)
    try:
        ppr_top_nodes = ppr_graph_traversal(G, matched_nodes, top_k=top_k)
    except Exception as exc:
        print(f"  [-] Lỗi khi chạy PPR: {exc}")
        return []

    if ppr_top_nodes:
        for node, score in ppr_top_nodes:
            print(f"  - {node:<40} score={score:.6f}")
    else:
        print("  [!] CẢNH BÁO: PPR không tìm được đường đi / không có node nào được kích hoạt.")
    return ppr_top_nodes


def step4_retrieve_context(ppr_top_nodes: list, G, keywords: list) -> list:
    print("\n" + "-" * 70)
    print("[BƯỚC 4] Gom Context & kiểm tra từ khóa (retrieve_context_from_nodes)")
    print("-" * 70)
    try:
        retrieved_chunks = retrieve_context_from_nodes(G, ppr_top_nodes)
    except Exception as exc:
        print(f"  [-] Lỗi khi truy xuất context: {exc}")
        return []

    print(f"  => Tổng số chunk lấy được: {len(retrieved_chunks)}")

    if keywords:
        print(f"  => Từ khóa cốt lõi cần kiểm tra: {keywords}")
        hit_chunks = [c for c in retrieved_chunks if any(k.lower() in c.lower() for k in keywords)]
        print(f"  => Số chunk chứa từ khóa cốt lõi: {len(hit_chunks)}")
        if hit_chunks:
            print("  [+] Các chunk khớp với từ khóa:")
            for c in hit_chunks:
                print(f"    * {c[:200]}{'...' if len(c) > 200 else ''}")
        else:
            print("  [!] CẢNH BÁO: KHÔNG có chunk nào chứa từ khóa cốt lõi của câu hỏi.")
    else:
        print("  [i] Không có từ khóa nào được chỉ định để kiểm tra (xem --keywords).")

    print("\n  Tóm tắt nội dung các chunk đã lấy được (tối đa 10 chunk đầu):")
    if retrieved_chunks:
        for i, c in enumerate(retrieved_chunks[:10], start=1):
            print(f"  [{i}] {c[:160]}{'...' if len(c) > 160 else ''}")
    else:
        print("  (Không có chunk nào.)")

    return retrieved_chunks


def step5_generate_answer(question: str, retrieved_chunks: list, max_chunks: int = MAX_GENERATION_CHUNKS) -> str:
    print("\n" + "-" * 70)
    print(f"[BƯỚC 5] Sinh câu trả lời (generate_answer_with_context, dùng {min(len(retrieved_chunks), max_chunks)} chunk)")
    print("-" * 70)
    used_chunks = retrieved_chunks[:max_chunks]
    try:
        answer = generate_answer_with_context(question, used_chunks)
    except Exception as exc:
        print(f"  [-] Lỗi khi gọi LLM sinh câu trả lời: {exc}")
        return "Dữ liệu hiện tại của hệ thống không đủ thông tin để trả lời câu hỏi này."

    print(f"  => Câu trả lời: {answer}")
    return answer


def run_check(question: str, keywords: list, top_k: int, threshold: int, max_chunks: int):
    print("=" * 70)
    print(f"[?] CÂU HỎI: {question}")
    print("=" * 70)

    G = load_graph()
    if G is None:
        return

    extracted_entities = step1_extract_entities(question)
    matched_nodes = step2_fuzzy_match(extracted_entities, G, threshold=threshold)
    ppr_top_nodes = step3_ppr_traversal(matched_nodes, G, top_k=top_k)
    retrieved_chunks = step4_retrieve_context(ppr_top_nodes, G, keywords)
    answer = step5_generate_answer(question, retrieved_chunks, max_chunks=max_chunks)

    print("\n" + "=" * 70)
    print("[+] TỔNG KẾT CHẨN ĐOÁN")
    print("=" * 70)
    if not extracted_entities:
        print("  -> Đứt gãy tại BƯỚC 1: LLM không trích xuất được thực thể từ câu hỏi.")
    elif not matched_nodes:
        print("  -> Đứt gãy tại BƯỚC 2: Không entity nào khớp đủ ngưỡng với node trong đồ thị.")
    elif not ppr_top_nodes:
        print("  -> Đứt gãy tại BƯỚC 3: PPR không lan truyền được tới node liên quan.")
    elif not retrieved_chunks:
        print("  -> Đứt gãy tại BƯỚC 4: Không truy xuất được chunk văn bản nào.")
    elif keywords and not any(k.lower() in c.lower() for c in retrieved_chunks for k in keywords):
        print("  -> Đứt gãy tại BƯỚC 4: Có chunk nhưng không chứa từ khóa cốt lõi cần tìm")
        print("     (đồ thị tri thức có thể chưa có thực thể/cạnh biểu diễn sự kiện này).")
    else:
        print("  -> Context có vẻ đầy đủ. Xem câu trả lời ở BƯỚC 5 để đánh giá chất lượng sinh văn bản.")


def main():
    parser = argparse.ArgumentParser(
        description="Chẩn đoán từng bước của pipeline GraphRAG-Local cho một câu hỏi cụ thể."
    )
    parser.add_argument("question", nargs="?",
                         default="Hồ Chí Minh tên thật là gì?",
                         help="Câu hỏi cần kiểm tra (mặc định: 'Hồ Chí Minh tên thật là gì?').")
    parser.add_argument("--keywords", default="",
                         help="Danh sách từ khóa cốt lõi cần kiểm tra trong context, ngăn cách bằng dấu phẩy "
                              "(ví dụ: 'Nguyễn Sinh Cung,Nguyễn Tất Thành,1911'). "
                              "Nếu không chỉ định, script sẽ tự nhận diện mốc thời gian trong câu hỏi.")
    parser.add_argument("--top-k", type=int, default=5, help="Số node tối đa lấy từ PPR (mặc định: 5).")
    parser.add_argument("--threshold", type=int, default=MATCH_THRESHOLD,
                         help=f"Ngưỡng điểm khớp mờ (mặc định: {MATCH_THRESHOLD}).")
    parser.add_argument("--max-chunks", type=int, default=MAX_GENERATION_CHUNKS,
                         help=f"Số chunk tối đa đưa vào LLM sinh câu trả lời (mặc định: {MAX_GENERATION_CHUNKS}).")
    args = parser.parse_args()

    if args.keywords.strip():
        keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    else:
        keywords = auto_detect_keywords(args.question)

    run_check(args.question, keywords, args.top_k, args.threshold, args.max_chunks)


if __name__ == "__main__":
    main()
