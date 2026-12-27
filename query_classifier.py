"""
T5.2: Query Classification - Phan loai cau hoi A-F

Phan loai:
- A: Dinh nghia (X la gi?)
- B: Hai thuc the (quan he X-Y?)
- C: Liet ke (dac diem/nguyen tac cua X?)
- D: Nhan qua (tai sao/dan den?)
- E: Tong quan (trinh bay ve X)
- F: Out-of-scope
"""

import re
import sys
from typing import Tuple, List, Dict
from dataclasses import dataclass

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


@dataclass
class QueryClass:
    type: str           # A, B, C, D, E, F
    name: str           # Ten loai cau hoi
    confidence: float   # Do tin cay 0-1
    reason: str         # Ly do phan loai


# =============================================================================
# Pattern Definitions
# =============================================================================

# Loai A: Dinh nghia
PATTERNS_A = [
    r"(.+)\s+là\s+gì\??",
    r"định\s+nghĩa\s+(.+)",
    r"(.+)\s+được\s+hiểu\s+như\s+thế\s+nào",
    r"(.+)\s+có\s+nghĩa\s+(là\s+)?gì",
    r"khái\s+niệm\s+(.+)",
    r"thế\s+nào\s+là\s+(.+)",
    r"hiểu\s+(.+)\s+như\s+thế\s+nào",
]

# Loai B: Hai thuc the / Quan he
PATTERNS_B = [
    r"mối\s+quan\s+hệ\s+giữa\s+(.+)\s+và\s+(.+)",
    r"quan\s+hệ\s+giữa\s+(.+)\s+với\s+(.+)",
    r"(.+)\s+liên\s+quan\s+đến\s+(.+)\s+như\s+thế\s+nào",
    r"(.+)\s+ảnh\s+hưởng\s+đến\s+(.+)",
    r"(.+)\s+tác\s+động\s+đến\s+(.+)",
    r"so\s+sánh\s+(.+)\s+và\s+(.+)",
    r"sự\s+khác\s+nhau\s+giữa\s+(.+)\s+và\s+(.+)",
    r"(.+)\s+gắn\s+liền\s+với\s+(.+)",
]

# Loai C: Liet ke
PATTERNS_C = [
    r"(những|các)\s+(đặc\s+điểm|nguyên\s+tắc|nội\s+dung|yêu\s+cầu|điều\s+kiện)",
    r"^nội\s+dung\s+(.+)",  # "Nội dung tư tưởng X"
    r"nêu\s+(các|những)\s+(.+)",
    r"liệt\s+kê\s+(.+)",
    r"trình\s+bày\s+(các|những)\s+(.+)",
    r"có\s+(những|bao\s+nhiêu)\s+(.+)",
    r"gồm\s+(những|các)\s+(.+)\s+nào",
    r"(đặc\s+điểm|nguyên\s+tắc|nội\s+dung)\s+của\s+(.+)",
    r"(.+)\s+bao\s+gồm\s+(những|các)\s+gì",
]

# Loai D: Nhan qua
PATTERNS_D = [
    r"(tại\s+sao|vì\s+sao)\s+(.+)",
    r"nguyên\s+nhân\s+(.+)",
    r"lý\s+do\s+(.+)",
    r"(.+)\s+dẫn\s+đến\s+(.+)",
    r"(.+)\s+gây\s+ra\s+(.+)",
    r"hậu\s+quả\s+của\s+(.+)",
    r"kết\s+quả\s+của\s+(.+)",
    r"(.+)\s+có\s+ý\s+nghĩa\s+gì",
    r"ý\s+nghĩa\s+của\s+(.+)",
    r"(.+)\s+để\s+làm\s+gì",
    r"mục\s+đích\s+của\s+(.+)",
]

# Loai E: Tong quan
PATTERNS_E = [
    r"trình\s+bày\s+về\s+(.+)",
    r"giới\s+thiệu\s+về\s+(.+)",
    r"nói\s+về\s+(.+)",
    r"cho\s+biết\s+về\s+(.+)",
    r"tổng\s+quan\s+về\s+(.+)",
    r"khái\s+quát\s+về\s+(.+)",
    r"phân\s+tích\s+(.+)",
    r"làm\s+rõ\s+(.+)",
]

# Loai F: Out-of-scope (keywords)
OUT_OF_SCOPE_KEYWORDS = [
    # Khong lien quan den tu tuong Ho Chi Minh
    "thời tiết", "bóng đá", "phim", "ca sĩ", "diễn viên",
    "công thức nấu ăn", "game", "mạng xã hội",
    # Cau hoi ca nhan
    "bạn là ai", "bạn tên gì", "bạn bao nhiêu tuổi",
    # Yeu cau hanh dong
    "viết cho tôi", "làm giúp", "giải bài",
]


# =============================================================================
# Classifier
# =============================================================================

def normalize_question(question: str) -> str:
    """Chuan hoa cau hoi"""
    q = question.strip().lower()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"[?!]+$", "", q)
    return q


def match_patterns(text: str, patterns: List[str]) -> Tuple[bool, str]:
    """Kiem tra text khop voi patterns nao"""
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return True, pattern
    return False, ""


def classify_query(question: str, seeds: List[Dict] = None) -> QueryClass:
    """
    Phan loai cau hoi thanh A-F

    Args:
        question: Cau hoi cua nguoi dung
        seeds: Danh sach entities da link (tu T5.1)

    Returns:
        QueryClass with type, name, confidence, reason
    """
    q = normalize_question(question)
    num_seeds = len(seeds) if seeds else 0

    # Check F: Out-of-scope
    for keyword in OUT_OF_SCOPE_KEYWORDS:
        if keyword in q:
            return QueryClass(
                type="F",
                name="Out-of-scope",
                confidence=0.9,
                reason=f"Keyword '{keyword}' out of scope"
            )

    # Neu khong co seeds va cau hoi khong ro rang
    if num_seeds == 0:
        # Van thu phan loai theo pattern
        pass

    # Check A: Dinh nghia
    matched, pattern = match_patterns(q, PATTERNS_A)
    if matched:
        return QueryClass(
            type="A",
            name="Definition",
            confidence=0.9,
            reason=f"Matched definition pattern"
        )

    # Check D: Nhan qua (kiem tra truoc C vi co overlap)
    matched, pattern = match_patterns(q, PATTERNS_D)
    if matched:
        return QueryClass(
            type="D",
            name="Causal",
            confidence=0.85,
            reason=f"Matched causal pattern"
        )

    # Check B: Hai thuc the
    matched, pattern = match_patterns(q, PATTERNS_B)
    if matched:
        return QueryClass(
            type="B",
            name="Two-Entity",
            confidence=0.9,
            reason=f"Matched two-entity pattern"
        )

    # Check B based on seeds: Neu co 2+ seeds khac loai
    if num_seeds >= 2:
        seed_types = set(s.get('type', '') for s in seeds)
        if len(seed_types) >= 2:
            return QueryClass(
                type="B",
                name="Two-Entity",
                confidence=0.75,
                reason=f"Multiple entity types in seeds: {seed_types}"
            )

    # Check C: Liet ke
    matched, pattern = match_patterns(q, PATTERNS_C)
    if matched:
        return QueryClass(
            type="C",
            name="Listing",
            confidence=0.85,
            reason=f"Matched listing pattern"
        )

    # Check E: Tong quan
    matched, pattern = match_patterns(q, PATTERNS_E)
    if matched:
        return QueryClass(
            type="E",
            name="Overview",
            confidence=0.8,
            reason=f"Matched overview pattern"
        )

    # Default: Neu co seeds -> E (Tong quan), khong co -> F
    if num_seeds > 0:
        return QueryClass(
            type="E",
            name="Overview",
            confidence=0.6,
            reason="Default to overview (has seeds but no pattern match)"
        )
    else:
        return QueryClass(
            type="F",
            name="Out-of-scope",
            confidence=0.5,
            reason="No seeds found and no pattern match"
        )


# =============================================================================
# Convenience Function
# =============================================================================

def classify(question: str, seeds: List[Dict] = None) -> str:
    """
    Convenience function - tra ve chi type (A-F)

    Usage:
        query_type = classify("Hồ Chí Minh là ai?")  # Returns "A"
    """
    result = classify_query(question, seeds)
    return result.type


# =============================================================================
# Test
# =============================================================================

def test_classification():
    """Test phan loai voi cac cau hoi mau"""

    test_cases = [
        # Type A: Definition
        ("Tư tưởng Hồ Chí Minh là gì?", "A"),
        ("Thế nào là độc lập dân tộc?", "A"),
        ("Khái niệm chủ nghĩa xã hội?", "A"),

        # Type B: Two-Entity
        ("Mối quan hệ giữa độc lập dân tộc và chủ nghĩa xã hội?", "B"),
        ("Chủ nghĩa Mác-Lênin ảnh hưởng đến Hồ Chí Minh như thế nào?", "B"),
        ("So sánh tư tưởng Hồ Chí Minh và chủ nghĩa Mác-Lênin?", "B"),

        # Type C: Listing
        ("Những đặc điểm của tư tưởng Hồ Chí Minh?", "C"),
        ("Các nguyên tắc xây dựng Đảng?", "C"),
        ("Nội dung tư tưởng đại đoàn kết?", "C"),

        # Type D: Causal
        ("Tại sao Hồ Chí Minh ra đi tìm đường cứu nước?", "D"),
        ("Cách mạng Tháng Tám có ý nghĩa gì?", "D"),
        ("Nguyên nhân thắng lợi của cách mạng?", "D"),

        # Type E: Overview
        ("Trình bày về cuộc đời Hồ Chí Minh?", "E"),
        ("Phân tích tư tưởng đạo đức Hồ Chí Minh?", "E"),
        ("Giới thiệu về Đảng Cộng sản Việt Nam?", "E"),

        # Type F: Out-of-scope
        ("Thời tiết hôm nay thế nào?", "F"),
        ("Bạn là ai?", "F"),
    ]

    print("=" * 70)
    print("T5.2: TEST QUERY CLASSIFICATION")
    print("=" * 70)

    correct = 0
    total = len(test_cases)

    for question, expected in test_cases:
        result = classify_query(question)
        status = "OK" if result.type == expected else "FAIL"
        if result.type == expected:
            correct += 1

        print(f"\n[{status}] {question}")
        print(f"  Expected: {expected}, Got: {result.type} ({result.name})")
        print(f"  Confidence: {result.confidence:.2f}, Reason: {result.reason}")

    print("\n" + "=" * 70)
    print(f"ACCURACY: {correct}/{total} ({100*correct/total:.1f}%)")
    print("=" * 70)


if __name__ == "__main__":
    test_classification()
