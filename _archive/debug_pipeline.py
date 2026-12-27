import sys
import io
import os
import pickle

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from graphrag_core import (
    extract_entities_from_query,
    match_entities_to_graph,
    ppr_graph_traversal,
    retrieve_context_from_nodes,
)

DEFAULT_QUESTION = "Ngày 5/6/1911 có ý nghĩa như thế nào trong cuộc đời và sự nghiệp của Hồ Chí Minh?"
MATCH_THRESHOLD = 85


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


def debug_fuzzy_matching(extracted_entities, G, threshold=MATCH_THRESHOLD):
    """Chạy lại rapidfuzz trực tiếp để in điểm số chi tiết cho từng entity, không chỉ kết quả cuối."""
    from rapidfuzz import process, fuzz

    graph_nodes = list(G.nodes())
    details = []
    for entity in extracted_entities:
        if not entity:
            continue
        try:
            match = process.extractOne(entity, graph_nodes, scorer=fuzz.token_set_ratio)
        except Exception as exc:
            print(f"  [-] Lỗi khi khớp mờ '{entity}': {exc}")
            continue
        if match is None:
            details.append((entity, None, 0.0, False))
            continue
        node_name, score, _idx = match
        details.append((entity, node_name, score, score >= threshold))
    return details


def debug_question(question: str):
    print("\n" + "=" * 70)
    print(f"[?] CÂU HỎI: {question}")
    print("=" * 70)

    G = load_graph()
    if G is None:
        return

    # ----- BƯỚC 1: TRÍCH XUẤT THỰC THỂ -----
    print("\n[BƯỚC 1] Trích xuất thực thể bằng LLM (extract_entities_from_query)")
    try:
        extracted_entities = extract_entities_from_query(question)
    except Exception as exc:
        print(f"  [-] Lỗi khi gọi LLM trích xuất thực thể: {exc}")
        extracted_entities = []

    if extracted_entities:
        for e in extracted_entities:
            print(f"  - {e}")
    else:
        print("  [!] LLM không trích xuất được thực thể nào. -> Pipeline sẽ đứt gãy ngay từ đây.")

    # ----- BƯỚC 2: KHỚP MỜ -----
    print(f"\n[BƯỚC 2] Khớp mờ với đồ thị (fuzz.token_set_ratio, threshold={MATCH_THRESHOLD})")
    match_details = debug_fuzzy_matching(extracted_entities, G)
    if match_details:
        for entity, node_name, score, passed in match_details:
            status = "OK" if passed else "LOẠI (dưới ngưỡng)"
            if node_name is None:
                print(f"  - '{entity}' -> Không tìm được node gần đúng nào. [{status}]")
            else:
                print(f"  - '{entity}' -> '{node_name}'  (score={score:.1f})  [{status}]")
    else:
        print("  [!] Không có entity nào để khớp (do Bước 1 trống).")

    try:
        matched_nodes = match_entities_to_graph(extracted_entities, G, threshold=MATCH_THRESHOLD)
    except Exception as exc:
        print(f"  [-] Lỗi khi gọi match_entities_to_graph: {exc}")
        matched_nodes = []

    print(f"\n  => matched_nodes (node mồi cho PPR): {matched_nodes}")
    if not matched_nodes:
        print("  [!] Không có node mồi nào vượt ngưỡng. -> PPR sẽ trả về rỗng, pipeline đứt gãy ở đây.")

    # ----- BƯỚC 3: PPR TRAVERSAL -----
    print("\n[BƯỚC 3] Duyệt đồ thị bằng Personalized PageRank (ppr_graph_traversal)")
    try:
        ppr_top_nodes = ppr_graph_traversal(G, matched_nodes, top_k=10)
    except Exception as exc:
        print(f"  [-] Lỗi khi chạy PPR: {exc}")
        ppr_top_nodes = []

    if ppr_top_nodes:
        for node, score in ppr_top_nodes:
            print(f"  - {node:<40} score={score:.6f}")
    else:
        print("  [!] PPR không trả về node nào (không có seed hợp lệ). -> Pipeline đứt gãy ở đây.")

    # ----- BƯỚC 4: LẤY CONTEXT -----
    print("\n[BƯỚC 4] Truy xuất context từ các node PPR (retrieve_context_from_nodes)")
    try:
        retrieved_chunks = retrieve_context_from_nodes(G, ppr_top_nodes)
    except Exception as exc:
        print(f"  [-] Lỗi khi truy xuất context: {exc}")
        retrieved_chunks = []

    print(f"  => Tổng số chunk lấy được: {len(retrieved_chunks)}")

    keyword_candidates = ["5/6/1911", "5 - 6 - 1911", "ngày 5/6/1911", "1911"]
    hit_chunks = [c for c in retrieved_chunks if any(k in c for k in keyword_candidates)]

    print(f"  => Số chunk có chứa mốc thời gian liên quan (1911): {len(hit_chunks)}")
    if hit_chunks:
        print("  [+] Các chunk khớp với sự kiện cần tìm:")
        for c in hit_chunks:
            print(f"    * {c[:200]}{'...' if len(c) > 200 else ''}")
    else:
        print("  [!] KHÔNG có chunk nào chứa mốc thời gian/sự kiện cần tìm.")
        print("      -> Đây là nguyên nhân khiến LLM phải trả lời 'không đủ thông tin'.")

    print("\n  Tóm tắt nội dung các chunk đã lấy được (tối đa 10 chunk đầu):")
    if retrieved_chunks:
        for i, c in enumerate(retrieved_chunks[:10], start=1):
            print(f"  [{i}] {c[:160]}{'...' if len(c) > 160 else ''}")
    else:
        print("  (Không có chunk nào.)")

    print("\n" + "=" * 70)
    print("[+] TỔNG KẾT CHẨN ĐOÁN")
    print("=" * 70)
    if not extracted_entities:
        print("  -> Lỗi tại BƯỚC 1: LLM không trích xuất được thực thể từ câu hỏi.")
    elif not matched_nodes:
        print("  -> Lỗi tại BƯỚC 2: Không entity nào khớp đủ ngưỡng với node trong đồ thị")
        print("     (có thể do đồ thị không có node tương ứng, hoặc threshold quá cao).")
    elif not ppr_top_nodes:
        print("  -> Lỗi tại BƯỚC 3: PPR không lan truyền được tới node liên quan.")
    elif not hit_chunks:
        print("  -> Lỗi tại BƯỚC 4: Có node/chunk nhưng nội dung không chứa sự kiện cần tìm")
        print("     (node mồi có thể đã 'trôi' sang vùng kiến thức không liên quan,")
        print("     hoặc đồ thị tri thức chưa có thực thể/cạnh biểu diễn mốc thời gian này).")
    else:
        print("  -> Context có vẻ đầy đủ. Nếu LLM vẫn từ chối trả lời, kiểm tra lại")
        print("     prompt sinh câu trả lời (generate_answer_with_context) hoặc model.")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION
    debug_question(question)
