"""
Query Service - GraphRAG Pipeline hoan chinh

Pipeline:
1. Entity Linking (T5.1)
2. Query Classification (T5.2)
3. Graph Traversal (T5.3)
4. Chunk Ranking (T5.4)
5. Answer Generation (T5.5)
6. Quote Verification (T5.6)
7. Status Code (T5.7)
"""

import sys
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Import modules
from entity_linker import link_entities, EntityLinker
from query_classifier import classify_query, QueryClass
from graph_traversal import traverse_graph, TraversalResult
from chunk_ranker import rank_chunks, RankedChunk
from answer_generator import generate_answer, Answer
from quote_verifier import verify_quotes, VerificationResult, StatusCode


@dataclass
class QueryResponse:
    """Response tu Query Service"""
    question: str
    answer: str
    status: str
    confidence: float
    query_type: str
    query_type_name: str
    seeds: List[Dict]
    sources: List[str]
    quotes: List[str]
    verified_quotes: int
    total_quotes: int
    entities_found: int
    chunks_used: int
    processing_time_ms: int
    details: Dict


class QueryService:
    """GraphRAG Query Service"""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.linker = EntityLinker()

    def close(self):
        self.linker.close()

    def query(self, question: str) -> QueryResponse:
        """
        Xu ly cau hoi va tra ve ket qua

        Args:
            question: Cau hoi cua nguoi dung

        Returns:
            QueryResponse
        """
        start_time = time.time()

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Question: {question}")
            print('='*60)

        # Step 1: Entity Linking
        if self.verbose:
            print("\n[1] Entity Linking...")
        seeds = self.linker.link_question(question, max_seeds=4)
        seed_names = [s['name'] for s in seeds]
        if self.verbose:
            print(f"    Seeds: {seed_names}")

        # Step 2: Query Classification
        if self.verbose:
            print("\n[2] Query Classification...")
        qclass = classify_query(question, seeds)
        if self.verbose:
            print(f"    Type: {qclass.type} ({qclass.name})")

        # Handle out-of-scope
        if qclass.type == "F":
            return self._out_of_scope_response(question, qclass, start_time)

        # Step 3: Graph Traversal
        if self.verbose:
            print("\n[3] Graph Traversal...")
        traversal = traverse_graph(qclass.type, seeds)
        if self.verbose:
            print(f"    Entities: {len(traversal.entities)}, Chunks: {len(traversal.chunks)}")

        # Step 4: Chunk Ranking. The ranker may recover chunks that are not
        # connected to the graph through its corpus-wide lexical fallback.
        if self.verbose:
            print("\n[4] Chunk Ranking...")
        chunk_ids = [c['id'] for c in traversal.chunks]
        ranked = rank_chunks(chunk_ids, seeds, question, top_k=5)

        if not ranked:
            return self._no_info_response(question, qclass, seeds, start_time,
                                          traversal=traversal)
        if self.verbose:
            print(f"    Top chunks: {[r.chunk_id for r in ranked[:3]]}")

        # Prepare chunks for generation
        chunks_for_gen = [
            {'chunk_id': r.chunk_id, 'text': r.text, 'score': r.score}
            for r in ranked
        ]

        # Step 5: Answer Generation
        if self.verbose:
            print("\n[5] Answer Generation...")
        answer = generate_answer(question, chunks_for_gen, traversal.entities)
        if self.verbose:
            print(f"    Status: {answer.status}, Confidence: {answer.confidence:.2f}")

        # Step 6: Quote Verification
        if self.verbose:
            print("\n[6] Quote Verification...")
        verification = verify_quotes(
            answer.text, answer.quotes, chunks_for_gen, qclass.type
        )
        if self.verbose:
            print(f"    Verified: {verification.valid_count}/{verification.total_quotes}")

        # Calculate processing time
        processing_time = int((time.time() - start_time) * 1000)

        # Build response
        return QueryResponse(
            question=question,
            answer=answer.text,
            status=verification.status,
            confidence=verification.confidence,
            query_type=qclass.type,
            query_type_name=qclass.name,
            seeds=[{'name': s['name'], 'type': s['type']} for s in seeds],
            sources=answer.sources,
            quotes=answer.quotes,
            verified_quotes=verification.valid_count,
            total_quotes=verification.total_quotes,
            entities_found=len(traversal.entities),
            chunks_used=len(ranked),
            processing_time_ms=processing_time,
            details={
                'traversal_method': traversal.traversal_method,
                'query_confidence': qclass.confidence,
                'answer_confidence': answer.confidence,
                'verification_details': verification.details,
                'retrieval_trace': {
                    'seed_entities': seeds,
                    'graph_chunk_ids': chunk_ids,
                    'ranked_chunks': [
                        {'chunk_id': r.chunk_id, 'score': r.score,
                         'source': r.source, 'details': r.relevance_detail}
                        for r in ranked
                    ],
                    'fulltext_chunk_ids': [r.chunk_id for r in ranked
                                          if r.source in {'fulltext', 'both'}],
                    'final_context_ids': [r.chunk_id for r in ranked],
                }
            }
        )

    def _out_of_scope_response(self, question: str, qclass: QueryClass,
                                start_time: float) -> QueryResponse:
        """Response cho cau hoi ngoai pham vi"""
        processing_time = int((time.time() - start_time) * 1000)

        return QueryResponse(
            question=question,
            answer="Xin lỗi, câu hỏi này nằm ngoài phạm vi tài liệu về Tư tưởng Hồ Chí Minh. "
                   "Vui lòng đặt câu hỏi liên quan đến tư tưởng, cuộc đời và sự nghiệp của Chủ tịch Hồ Chí Minh.",
            status=StatusCode.OUT_OF_SCOPE,
            confidence=0.0,
            query_type=qclass.type,
            query_type_name=qclass.name,
            seeds=[],
            sources=[],
            quotes=[],
            verified_quotes=0,
            total_quotes=0,
            entities_found=0,
            chunks_used=0,
            processing_time_ms=processing_time,
            details={'reason': qclass.reason}
        )

    def _no_info_response(self, question: str, qclass: QueryClass,
                          seeds: List[Dict], start_time: float,
                          traversal: Optional[TraversalResult] = None) -> QueryResponse:
        """Response khi khong tim thay thong tin"""
        processing_time = int((time.time() - start_time) * 1000)

        return QueryResponse(
            question=question,
            answer="Không tìm thấy thông tin liên quan trong tài liệu. "
                   "Vui lòng thử đặt câu hỏi theo cách khác hoặc hỏi về chủ đề cụ thể hơn.",
            status=StatusCode.NO_INFO,
            confidence=0.2,
            query_type=qclass.type,
            query_type_name=qclass.name,
            seeds=[{'name': s['name'], 'type': s['type']} for s in seeds],
            sources=[],
            quotes=[],
            verified_quotes=0,
            total_quotes=0,
            entities_found=0,
            chunks_used=0,
            processing_time_ms=processing_time,
            details={
                'reason': 'No ranked chunks found',
                'retrieval_trace': {
                    'seed_entities': seeds,
                    'graph_chunk_ids': [c.get('id') for c in (traversal.chunks if traversal else [])],
                    'ranked_chunks': [],
                    'fulltext_chunk_ids': [],
                    'final_context_ids': [],
                }
            }
        )


# =============================================================================
# Convenience Function
# =============================================================================

def ask(question: str, verbose: bool = False) -> QueryResponse:
    """
    Convenience function de hoi dap

    Usage:
        response = ask("Tư tưởng Hồ Chí Minh là gì?")
        print(response.answer)
    """
    service = QueryService(verbose=verbose)
    try:
        return service.query(question)
    finally:
        service.close()


def ask_simple(question: str) -> str:
    """
    Ham don gian chi tra ve cau tra loi

    Usage:
        answer = ask_simple("Tư tưởng Hồ Chí Minh là gì?")
    """
    response = ask(question)
    return response.answer


# =============================================================================
# Interactive Mode
# =============================================================================

def interactive_mode():
    """Che do tuong tac"""
    print("=" * 60)
    print("GraphRAG Query Service - Tư tưởng Hồ Chí Minh")
    print("=" * 60)
    print("Nhập câu hỏi hoặc 'quit' để thoát.")
    print()

    service = QueryService(verbose=False)

    try:
        while True:
            question = input("Câu hỏi: ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("Tạm biệt!")
                break

            if not question:
                continue

            print("\nĐang xử lý...\n")
            response = service.query(question)

            print(f"[{response.status}] (confidence: {response.confidence:.2f}, "
                  f"time: {response.processing_time_ms}ms)")
            print(f"Query Type: {response.query_type} ({response.query_type_name})")
            print(f"Seeds: {[s['name'] for s in response.seeds]}")
            print(f"Sources: {response.sources[:3]}")
            print()
            print("=" * 40)
            print("TRẢ LỜI:")
            print("=" * 40)
            print(response.answer)
            print()

            if response.quotes:
                print(f"Trích dẫn ({response.verified_quotes}/{response.total_quotes} verified):")
                for q in response.quotes[:3]:
                    print(f"  - \"{q[:60]}...\"" if len(q) > 60 else f"  - \"{q}\"")

            print("\n" + "-" * 60 + "\n")

    finally:
        service.close()


# =============================================================================
# Test
# =============================================================================

def test_query_service():
    """Test Query Service"""
    test_questions = [
        "Tư tưởng Hồ Chí Minh là gì?",
        "Mối quan hệ giữa độc lập dân tộc và chủ nghĩa xã hội?",
        "Những đặc điểm của tư tưởng Hồ Chí Minh?",
        "Tại sao Hồ Chí Minh ra đi tìm đường cứu nước?",
        "Thời tiết hôm nay thế nào?",  # Out of scope
    ]

    print("=" * 70)
    print("GRAPHRAG QUERY SERVICE - FULL PIPELINE TEST")
    print("=" * 70)

    service = QueryService(verbose=True)

    try:
        for i, question in enumerate(test_questions, 1):
            print(f"\n{'#'*70}")
            print(f"# TEST {i}")
            print('#'*70)

            response = service.query(question)

            print(f"\n--- RESULT ---")
            print(f"Status: {response.status}")
            print(f"Confidence: {response.confidence:.2f}")
            print(f"Time: {response.processing_time_ms}ms")
            print(f"Seeds: {[s['name'] for s in response.seeds]}")
            print(f"Entities: {response.entities_found}, Chunks: {response.chunks_used}")
            print(f"Quotes: {response.verified_quotes}/{response.total_quotes} verified")
            print(f"\nAnswer:\n{response.answer[:500]}...")

    finally:
        service.close()

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "-i":
        interactive_mode()
    else:
        test_query_service()
