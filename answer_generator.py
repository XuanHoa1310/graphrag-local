"""
T5.5: Answer Generation - Sinh cau tra loi voi LLM

Su dung prompt template ans-v1:
- Context tu ranked chunks
- Entities va relations lien quan
- Yeu cau trich dan nguon
"""

import sys
import json
import requests
from typing import List, Dict, Optional
from dataclasses import dataclass

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b-instruct"


@dataclass
class Answer:
    text: str               # Cau tra loi
    quotes: List[str]       # Cac trich dan
    sources: List[str]      # Chunk IDs nguon
    confidence: float       # Do tin cay 0-1
    status: str             # OK, PARTIAL, NO_INFO, ERROR


# =============================================================================
# Prompt Templates
# =============================================================================

SYSTEM_PROMPT = """Bạn là trợ lý chuyên về Tư tưởng Hồ Chí Minh. Nhiệm vụ của bạn là trả lời câu hỏi dựa trên các đoạn văn bản được cung cấp.

Quy tắc:
1. CHỈ sử dụng thông tin từ các đoạn văn bản được cung cấp
2. Nếu không tìm thấy thông tin, trả lời "Không tìm thấy thông tin trong tài liệu"
3. Trích dẫn nguyên văn các câu quan trọng bằng dấu ngoặc kép ""
4. Trả lời ngắn gọn, súc tích, đúng trọng tâm câu hỏi
5. Sử dụng tiếng Việt chuẩn"""

ANS_PROMPT_V1 = """Dựa trên các đoạn văn bản sau đây, hãy trả lời câu hỏi.

### THÔNG TIN THỰC THỂ LIÊN QUAN:
{entities}

### CÁC ĐOẠN VĂN BẢN:
{context}

### CÂU HỎI:
{question}

### YÊU CẦU:
- Trả lời dựa trên thông tin trong các đoạn văn bản
- Trích dẫn nguyên văn các ý quan trọng
- Nếu không có thông tin, nói rõ "Không tìm thấy thông tin"

### TRẢ LỜI:"""


# =============================================================================
# LLM Interface
# =============================================================================

def call_ollama(prompt: str, system: str = SYSTEM_PROMPT,
                temperature: float = 0.3, max_tokens: int = 1024) -> str:
    """Goi Ollama API"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                }
            },
            timeout=120
        )
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.ConnectionError:
        return "[ERROR] Không thể kết nối Ollama. Hãy chạy: ollama serve"
    except Exception as e:
        return f"[ERROR] {str(e)}"


# =============================================================================
# Answer Generator
# =============================================================================

class AnswerGenerator:
    def __init__(self, model: str = MODEL):
        self.model = model

    def generate(self, question: str, chunks: List[Dict],
                 entities: List[Dict] = None,
                 verbose: bool = False) -> Answer:
        """
        Sinh cau tra loi tu context

        Args:
            question: Cau hoi
            chunks: Ranked chunks [{chunk_id, text, score}, ...]
            entities: Entities lien quan [{name, type}, ...]
            verbose: In chi tiet

        Returns:
            Answer object
        """
        if verbose:
            print(f"\n[Answer Generation] Question: {question}")
            print(f"  Context: {len(chunks)} chunks, {len(entities or [])} entities")

        # Kiem tra co context khong
        if not chunks:
            return Answer(
                text="Không tìm thấy thông tin liên quan trong tài liệu.",
                quotes=[],
                sources=[],
                confidence=0.0,
                status="NO_INFO"
            )

        # Build context
        context = self._build_context(chunks)
        entities_text = self._build_entities_text(entities)

        # Build prompt
        prompt = ANS_PROMPT_V1.format(
            entities=entities_text,
            context=context,
            question=question
        )

        if verbose:
            print(f"  Prompt length: {len(prompt)} chars")

        # Call LLM
        response = call_ollama(prompt)

        if verbose:
            print(f"  Response length: {len(response)} chars")

        # Parse response
        if response.startswith("[ERROR]"):
            return Answer(
                text=response,
                quotes=[],
                sources=[],
                confidence=0.0,
                status="ERROR"
            )

        # Extract quotes and determine confidence
        quotes = self._extract_quotes(response)
        sources = [c.get('chunk_id', c.get('id', '')) for c in chunks[:3]]
        confidence = self._estimate_confidence(response, chunks)
        status = "OK" if confidence > 0.5 else "PARTIAL"

        return Answer(
            text=response.strip(),
            quotes=quotes,
            sources=sources,
            confidence=confidence,
            status=status
        )

    def _build_context(self, chunks: List[Dict], max_chars: int = 4000) -> str:
        """Xay dung context tu chunks"""
        context_parts = []
        total_chars = 0

        for i, chunk in enumerate(chunks, 1):
            text = chunk.get('text', '')
            chunk_id = chunk.get('chunk_id', chunk.get('id', f'chunk_{i}'))

            # Truncate if needed
            if total_chars + len(text) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 100:
                    text = text[:remaining] + "..."
                else:
                    break

            context_parts.append(f"[{chunk_id}]\n{text}")
            total_chars += len(text)

        return "\n\n".join(context_parts)

    def _build_entities_text(self, entities: List[Dict]) -> str:
        """Xay dung text mo ta entities"""
        if not entities:
            return "Không có thông tin thực thể"

        lines = []
        for e in entities[:10]:  # Max 10 entities
            name = e.get('name', e.get('canonical_name', ''))
            etype = e.get('type', '')
            if name:
                lines.append(f"- {name} ({etype})")

        return "\n".join(lines) if lines else "Không có thông tin thực thể"

    def _extract_quotes(self, text: str) -> List[str]:
        """Trich xuat cac trich dan tu cau tra loi"""
        import re
        # Tim cac chuoi trong ngoac kep
        quotes = re.findall(r'"([^"]+)"', text)
        # Loc bo cac quote qua ngan
        return [q for q in quotes if len(q) > 10]

    def _estimate_confidence(self, response: str, chunks: List[Dict]) -> float:
        """Uoc tinh do tin cay cua cau tra loi"""
        # Factors:
        # 1. Response length (longer = more info = higher confidence)
        # 2. Has quotes (trích dẫn = higher confidence)
        # 3. No "không tìm thấy" phrases

        score = 0.5  # Base score

        # Length factor
        if len(response) > 200:
            score += 0.2
        elif len(response) > 100:
            score += 0.1

        # Quote factor
        quotes = self._extract_quotes(response)
        if quotes:
            score += 0.1 * min(len(quotes), 3)

        # Negative phrases
        negative_phrases = ["không tìm thấy", "không có thông tin",
                          "không rõ", "không biết"]
        for phrase in negative_phrases:
            if phrase in response.lower():
                score -= 0.3
                break

        return max(0.0, min(1.0, score))


# =============================================================================
# Convenience Function
# =============================================================================

def generate_answer(question: str, chunks: List[Dict],
                    entities: List[Dict] = None,
                    verbose: bool = False) -> Answer:
    """
    Convenience function de sinh cau tra loi

    Usage:
        answer = generate_answer(question, ranked_chunks, entities)
    """
    generator = AnswerGenerator()
    return generator.generate(question, chunks, entities, verbose)


# =============================================================================
# Test
# =============================================================================

def test_answer_generation():
    """Test answer generation"""
    from entity_linker import link_entities
    from query_classifier import classify_query
    from graph_traversal import traverse_graph
    from chunk_ranker import rank_chunks

    test_questions = [
        "Tư tưởng Hồ Chí Minh là gì?",
        "Tại sao Hồ Chí Minh ra đi tìm đường cứu nước?",
    ]

    print("=" * 70)
    print("T5.5: TEST ANSWER GENERATION")
    print("=" * 70)

    generator = AnswerGenerator()

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*70}")
        print(f"[{i}] {question}")
        print("=" * 70)

        # Pipeline
        print("\n[1] Entity Linking...")
        seeds = link_entities(question, max_seeds=4)
        print(f"    Seeds: {[s['name'] for s in seeds]}")

        print("\n[2] Query Classification...")
        qclass = classify_query(question, seeds)
        print(f"    Type: {qclass.type} ({qclass.name})")

        print("\n[3] Graph Traversal...")
        result = traverse_graph(qclass.type, seeds)
        print(f"    Entities: {len(result.entities)}, Chunks: {len(result.chunks)}")

        if not result.chunks:
            print("    No chunks found, skipping...")
            continue

        print("\n[4] Chunk Ranking...")
        chunk_ids = [c['id'] for c in result.chunks]
        ranked = rank_chunks(chunk_ids, seeds, question, top_k=3)
        print(f"    Top chunks: {[r.chunk_id for r in ranked]}")

        # Convert to dict for generator
        chunks_for_gen = [
            {'chunk_id': r.chunk_id, 'text': r.text, 'score': r.score}
            for r in ranked
        ]

        print("\n[5] Answer Generation...")
        answer = generator.generate(
            question, chunks_for_gen, result.entities, verbose=False
        )

        print(f"\n--- ANSWER ---")
        print(f"Status: {answer.status} (confidence: {answer.confidence:.2f})")
        print(f"Sources: {answer.sources}")
        print(f"\n{answer.text}")

        if answer.quotes:
            print(f"\nQuotes extracted: {len(answer.quotes)}")
            for q in answer.quotes[:3]:
                print(f"  - \"{q[:50]}...\"" if len(q) > 50 else f"  - \"{q}\"")

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_answer_generation()
