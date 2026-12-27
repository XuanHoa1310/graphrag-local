import sys
import io
import json
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from graphrag_core import generate_answer_with_context

MAX_CONTEXT_CHUNKS = 7


def run_generation_evaluation():
    print("[+] Bắt đầu chạy kiểm thử tự động Khâu 3 (Generation)...")

    # 1. Đọc báo cáo truy xuất từ Khâu 2
    input_report = "retrieval_evaluation_report.json"
    if not os.path.exists(input_report):
        print(f"[-] Không tìm thấy file báo cáo truy xuất tại: {input_report}")
        return

    with open(input_report, 'r', encoding='utf-8') as f:
        retrieval_results = json.load(f)
    print(f"[+] Đã tải {len(retrieval_results)} câu hỏi từ báo cáo truy xuất.")

    generation_results = []

    for item in retrieval_results:
        q_id = item.get("query_id", "")
        question = item.get("question", "")
        expected_route = item.get("expected_route", "")
        retrieved_chunks = item.get("retrieved_chunks", []) or []

        print(f"\n--------------------------------------------------")
        print(f"Đang sinh câu trả lời cho [{q_id}]: {question}")

        used_chunks = retrieved_chunks[:MAX_CONTEXT_CHUNKS]
        used_chunks_count = len(used_chunks)
        print(f"[+] Sử dụng {used_chunks_count}/{len(retrieved_chunks)} đoạn văn bản làm Context.")

        try:
            generated_answer = generate_answer_with_context(question, used_chunks)
        except Exception as exc:
            print(f"[-] Lỗi khi sinh câu trả lời cho [{q_id}]: {exc}")
            generated_answer = "Dữ liệu hiện tại của hệ thống không đủ thông tin để trả lời câu hỏi này."

        print(f"[+] Câu trả lời sinh ra: {generated_answer}")

        result_entry = {
            "query_id": q_id,
            "question": question,
            "expected_route": expected_route,
            "used_chunks_count": used_chunks_count,
            "generated_answer": generated_answer
        }

        generation_results.append(result_entry)

    # 2. Xuất báo cáo ra file JSON
    output_report = "generation_evaluation_report.json"
    with open(output_report, 'w', encoding='utf-8') as f:
        json.dump(generation_results, f, ensure_ascii=False, indent=4)

    print(f"\n[+] Đã hoàn tất! Báo cáo kiểm thử sinh văn bản đã lưu tại: {output_report}")


if __name__ == "__main__":
    run_generation_evaluation()
