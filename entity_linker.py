"""
T5.1: Entity Linking - Lien ket cau hoi voi entities trong do thi

Chuc nang:
1. Trich xuat n-grams tu cau hoi (1-6 tu)
2. Tim exact match voi name_folded
3. Fallback sang fulltext search
4. Tra ve toi da 4 seeds

Thiet ke theo PDF:
- n-gram 1-6 tu khop norm roi folded
- Neu khong co thi fulltext top 5
- Escape ky tu Lucene
- Toi da 4 seed
"""

import os
import re
import sys
import unicodedata
from typing import List, Dict, Tuple, Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from neo4j import GraphDatabase

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")


# =============================================================================
# Text Utilities
# =============================================================================

def nfc(s: str) -> str:
    """Chuan hoa Unicode NFC"""
    return unicodedata.normalize("NFC", s)


def fold(s: str) -> str:
    """Chuan hoa: NFC + lowercase + gop khoang trang"""
    return re.sub(r"\s+", " ", nfc(s).casefold()).strip()


def remove_accents(s: str) -> str:
    """Bo dau tieng Viet (dung cho fuzzy matching)"""
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def escape_lucene(s: str) -> str:
    """Escape ky tu dac biet cua Lucene"""
    special_chars = r'+-&|!(){}[]^"~*?:\/'
    for char in special_chars:
        s = s.replace(char, f"\\{char}")
    return s


# =============================================================================
# N-gram Generation
# =============================================================================

def generate_ngrams(text: str, min_n: int = 1, max_n: int = 6) -> List[str]:
    """
    Tao n-grams tu cau hoi (1-6 tu)
    Uu tien n-gram dai truoc (de match entity name dai)
    """
    # Tokenize
    words = text.split()
    if not words:
        return []

    ngrams = []

    # Tao n-grams tu dai den ngan
    for n in range(min(max_n, len(words)), min_n - 1, -1):
        for i in range(len(words) - n + 1):
            ngram = " ".join(words[i:i + n])
            if len(ngram) >= 2:  # Bo qua ngram qua ngan
                ngrams.append(ngram)

    return ngrams


# =============================================================================
# Stop words - Khong nen la entity
# =============================================================================

STOP_WORDS = {
    # Dai tu, tu chi dinh
    "tôi", "bạn", "chúng ta", "họ", "nó", "này", "đó", "kia", "đây",
    # Tu hoi
    "gì", "nào", "sao", "như thế nào", "bao nhiêu", "khi nào", "ở đâu",
    "ai", "cái gì", "việc gì", "điều gì",
    # Gioi tu, lien tu
    "của", "và", "với", "trong", "trên", "dưới", "về", "cho", "từ", "đến",
    "là", "được", "bị", "có", "không", "những", "các", "một", "này", "đó",
    # Tu chung
    "người", "việc", "điều", "cách", "vấn đề", "nội dung", "ý nghĩa",
}


LOW_QUALITY_SINGLETONS = {
    "đức", "đạo", "người", "đảng", "nhà", "nước", "dân", "cách", "mạng",
    "tư tưởng", "quan điểm", "nội dung", "ý nghĩa",
}
LEADING_FUNCTION_WORDS = {
    "của", "và", "với", "trong", "trên", "dưới", "về", "cho", "từ", "đến",
    "theo", "tại", "bởi", "do", "là", "được", "bị", "nhằm",
}


def is_stop_ngram(ngram: str) -> bool:
    """Reject generic question words and ambiguous short candidate phrases."""
    folded = fold(ngram)
    words = folded.split()
    if folded in STOP_WORDS or len(folded) < 2:
        return True
    if words and words[0] in LEADING_FUNCTION_WORDS:
        return True
    return len(words) == 1 and folded in LOW_QUALITY_SINGLETONS


def _candidate_quality(text: str) -> float:
    """Cheap confidence prior used before querying fuzzy/full-text matches."""
    value = fold(text)
    words = value.split()
    if not words or is_stop_ngram(value):
        return 0.0
    # Full-text fallback must receive noun-like phrases, not fragments of a clause.
    if len(words) > 1 and any(word in LEADING_FUNCTION_WORDS for word in words):
        return 0.0
    if len(words) == 1:
        return 0.55 if len(value) >= 5 else 0.0
    return min(1.0, 0.65 + 0.08 * min(len(words), 4))


# =============================================================================
# Entity Linker Class
# =============================================================================

class EntityLinker:
    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER,
                 password: str = NEO4J_PASSWORD):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._entity_cache = {}  # Cache de tranh query lap lai

    def close(self):
        self.driver.close()

    def _exact_match(self, session, text: str) -> Optional[Dict]:
        """Tim exact match theo name_folded"""
        folded = fold(text)

        result = session.run("""
            MATCH (e:Entity)
            WHERE e.name_folded = $folded OR e.canonical_name = $text
            RETURN e.entity_id AS id, e.canonical_name AS name,
                   e.type AS type, 1.0 AS score
            LIMIT 1
        """, folded=folded.replace(" ", ""), text=text)

        record = result.single()
        if record:
            return dict(record)
        return None

    def _fulltext_search(self, session, text: str, limit: int = 5) -> List[Dict]:
        """Tim bang fulltext search"""
        escaped = escape_lucene(text)

        try:
            result = session.run("""
                CALL db.index.fulltext.queryNodes('entity_fulltext', $term)
                YIELD node, score
                RETURN node.entity_id AS id, node.canonical_name AS name,
                       node.type AS type, score
                ORDER BY score DESC
                LIMIT $lim
            """, term=escaped, lim=limit)

            return [dict(r) for r in result]
        except Exception as e:
            print(f"  Fulltext search error: {e}")
            return []

    def _fuzzy_match(self, session, text: str, threshold: float = 0.8) -> List[Dict]:
        """Tim bang fuzzy matching (dung khi fulltext khong co ket qua)"""
        folded = fold(text)

        # Tim entities co ten gan giong
        result = session.run("""
            MATCH (e:Entity)
            WHERE size(e.name_folded) > 0
            WITH e,
                 toFloat(size(apoc.text.levenshteinDistance($folded, e.name_folded))) AS dist,
                 toFloat(size(e.name_folded)) AS len
            WHERE dist / len < $threshold
            RETURN e.entity_id AS id, e.canonical_name AS name,
                   e.type AS type, 1.0 - (dist / len) AS score
            ORDER BY score DESC
            LIMIT 5
        """, folded=folded.replace(" ", ""), threshold=1 - threshold)

        return [dict(r) for r in result]

    def link_question(self, question: str, max_seeds: int = 4,
                      verbose: bool = False) -> List[Dict]:
        """
        Lien ket cau hoi voi entities

        Args:
            question: Cau hoi cua nguoi dung
            max_seeds: So luong seeds toi da (default: 4)
            verbose: In chi tiet qua trinh

        Returns:
            List of dicts: [{id, name, type, score, match_type}, ...]
        """
        if verbose:
            print(f"\n[Entity Linking] Question: {question}")

        # Chuan hoa cau hoi
        question = nfc(question.strip())

        # Tao n-grams
        ngrams = generate_ngrams(question, min_n=1, max_n=6)
        if verbose:
            print(f"  Generated {len(ngrams)} n-grams")

        linked_entities = []
        matched_spans = set()  # Tranh match chong lap

        with self.driver.session() as session:
            # Buoc 1: Tim exact match cho tung n-gram
            for ngram in ngrams:
                if is_stop_ngram(ngram) or _candidate_quality(ngram) == 0:
                    continue

                # Exact matching is phrase-first: a shorter candidate is ignored
                # when it overlaps a longer already accepted span.
                ngram_folded = fold(ngram)
                if any(ngram_folded in span or span in ngram_folded
                       for span in matched_spans):
                    continue

                # Tim exact match
                entity = self._exact_match(session, ngram)
                if entity:
                    entity['match_type'] = 'exact'
                    entity['matched_text'] = ngram
                    linked_entities.append(entity)
                    matched_spans.add(ngram_folded)

                    if verbose:
                        print(f"  EXACT: '{ngram}' -> {entity['name']} ({entity['type']})")

                    if len(linked_entities) >= max_seeds:
                        break

            # Buoc 2: Fulltext search neu chua du seeds
            if len(linked_entities) < max_seeds:
                # Tim cac cum tu quan trong trong cau hoi
                important_ngrams = [ng for ng in ngrams[:20]
                                   if not is_stop_ngram(ng)
                                   and _candidate_quality(ng) > 0
                                   and len(ng.split()) >= 2]

                for ngram in important_ngrams[:5]:
                    ngram_folded = fold(ngram)
                    if any(ngram_folded in span or span in ngram_folded
                           for span in matched_spans):
                        continue

                    results = self._fulltext_search(session, ngram, limit=3)

                    for entity in results:
                        if entity['id'] not in [e['id'] for e in linked_entities]:
                            if entity['score'] >= 1.0:  # Chi lay ket qua co score cao
                                entity['match_type'] = 'fulltext'
                                entity['matched_text'] = ngram
                                linked_entities.append(entity)
                                matched_spans.add(ngram_folded)

                                if verbose:
                                    print(f"  FULLTEXT: '{ngram}' -> {entity['name']} "
                                          f"({entity['type']}) score={entity['score']:.2f}")

                                if len(linked_entities) >= max_seeds:
                                    break

                    if len(linked_entities) >= max_seeds:
                        break

            # Buoc 3: Fulltext tren toan bo cau hoi neu van chua co ket qua
            if len(linked_entities) == 0:
                if verbose:
                    print("  No exact/ngram matches, trying full question...")

                results = self._fulltext_search(session, question, limit=max_seeds)

                for entity in results:
                    entity['match_type'] = 'fulltext_full'
                    entity['matched_text'] = question
                    linked_entities.append(entity)

                    if verbose:
                        print(f"  FULLTEXT_FULL: {entity['name']} "
                              f"({entity['type']}) score={entity['score']:.2f}")

        # Sap xep theo score va gioi han
        linked_entities.sort(key=lambda x: x.get('score', 0), reverse=True)
        linked_entities = linked_entities[:max_seeds]

        if verbose:
            print(f"  Final seeds: {len(linked_entities)}")
            for e in linked_entities:
                print(f"    - {e['name']} ({e['type']}) [{e['match_type']}]")

        return linked_entities


# =============================================================================
# Convenience Functions
# =============================================================================

def link_entities(question: str, max_seeds: int = 4, verbose: bool = False) -> List[Dict]:
    """
    Convenience function de lien ket entities

    Usage:
        seeds = link_entities("Hồ Chí Minh sáng lập Đảng khi nào?")
    """
    linker = EntityLinker()
    try:
        return linker.link_question(question, max_seeds=max_seeds, verbose=verbose)
    finally:
        linker.close()


# =============================================================================
# Test
# =============================================================================

def test_entity_linking():
    """Test entity linking voi cac cau hoi mau"""

    test_questions = [
        "Hồ Chí Minh sinh năm nào?",
        "Tư tưởng Hồ Chí Minh là gì?",
        "Mối quan hệ giữa độc lập dân tộc và chủ nghĩa xã hội?",
        "Đảng Cộng sản Việt Nam được thành lập khi nào?",
        "Cách mạng Tháng Tám có ý nghĩa gì?",
        "Vì sao Hồ Chí Minh ra đi tìm đường cứu nước?",
        "Nội dung tư tưởng đại đoàn kết của Hồ Chí Minh?",
        "Chủ nghĩa Mác-Lênin ảnh hưởng như thế nào đến Việt Nam?",
    ]

    print("=" * 70)
    print("T5.1: TEST ENTITY LINKING")
    print("=" * 70)

    linker = EntityLinker()

    try:
        for i, question in enumerate(test_questions, 1):
            print(f"\n[{i}] {question}")
            print("-" * 60)

            seeds = linker.link_question(question, max_seeds=4, verbose=False)

            if seeds:
                for seed in seeds:
                    print(f"  -> {seed['name']}")
                    print(f"     Type: {seed['type']}, Match: {seed['match_type']}, "
                          f"Score: {seed.get('score', 0):.2f}")
            else:
                print("  -> NO SEEDS FOUND")

    finally:
        linker.close()

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_entity_linking()
