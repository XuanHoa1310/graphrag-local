"""
GraphRAG Query CLI - He thong moi voi Neo4j

Usage:
    python ask.py "Tư tưởng Hồ Chí Minh là gì?"
    python ask.py -i  # Che do tuong tac
    python ask.py -v "Câu hỏi"  # Verbose mode
"""

import argparse
import sys
import json

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from query_service import QueryService, ask as query_ask


def print_response(response, verbose=False):
    """In ket qua tra loi"""
    print()
    print("=" * 60)
    print(f"[{response.status}] Confidence: {response.confidence:.2f} | "
          f"Time: {response.processing_time_ms}ms")
    print("=" * 60)

    if verbose:
        print(f"\nQuery Type: {response.query_type} ({response.query_type_name})")
        print(f"Seeds: {[s['name'] for s in response.seeds]}")
        print(f"Entities: {response.entities_found} | Chunks: {response.chunks_used}")
        print(f"Sources: {response.sources[:3]}")

    print("\nTRẢ LỜI:")
    print("-" * 60)
    print(response.answer)
    print("-" * 60)

    if response.quotes:
        print(f"\nTRÍCH DẪN ({response.verified_quotes}/{response.total_quotes} verified):")
        for q in response.quotes[:3]:
            display = f'"{q[:80]}..."' if len(q) > 80 else f'"{q}"'
            print(f"  - {display}")

    if verbose and response.sources:
        print(f"\nNGUỒN: {', '.join(response.sources)}")

    print()


def interactive_mode(verbose=False):
    """Che do tuong tac"""
    print("=" * 60)
    print("GraphRAG Query Service - Tư tưởng Hồ Chí Minh")
    print("=" * 60)
    print("Nhập câu hỏi hoặc 'quit' để thoát.")
    print()

    service = QueryService(verbose=verbose)

    try:
        while True:
            try:
                question = input("Câu hỏi: ").strip()
            except EOFError:
                break

            if question.lower() in ['quit', 'exit', 'q', 'thoát']:
                print("Tạm biệt!")
                break

            if not question:
                continue

            print("\nĐang xử lý...")
            response = service.query(question)
            print_response(response, verbose=verbose)

    except KeyboardInterrupt:
        print("\n\nĐã dừng.")
    finally:
        service.close()


def main():
    parser = argparse.ArgumentParser(
        description="GraphRAG Query CLI - Hỏi đáp về Tư tưởng Hồ Chí Minh"
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Câu hỏi (bỏ trống để vào chế độ tương tác)"
    )
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Chế độ tương tác"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Hiển thị chi tiết"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON format"
    )

    args = parser.parse_args()

    # Interactive mode
    if args.interactive or not args.question:
        interactive_mode(verbose=args.verbose)
        return

    # Single question mode
    question = " ".join(args.question)
    response = query_ask(question, verbose=args.verbose)

    if args.json:
        # JSON output
        output = {
            "question": response.question,
            "answer": response.answer,
            "status": response.status,
            "confidence": response.confidence,
            "query_type": response.query_type,
            "seeds": response.seeds,
            "sources": response.sources,
            "quotes": response.quotes,
            "verified_quotes": response.verified_quotes,
            "processing_time_ms": response.processing_time_ms
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print_response(response, verbose=args.verbose)


if __name__ == "__main__":
    main()
