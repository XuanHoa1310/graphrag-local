"""
T5.6: Quote Verification - Xac minh trich dan co trong chunk khong
T5.7: Status Codes - Ma trang thai cho cau tra loi

Status Codes:
- OK: Tra loi thanh cong, co trich dan hop le
- PARTIAL: Tra loi duoc nhung thieu thong tin hoac trich dan khong chinh xac
- NO_INFO: Khong tim thay thong tin trong tai lieu
- OUT_OF_SCOPE: Cau hoi ngoai pham vi
- ERROR: Loi he thong
"""

import re
import sys
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from difflib import SequenceMatcher

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# =============================================================================
# Status Codes
# =============================================================================

class StatusCode:
    OK = "OK"                   # Thanh cong, trich dan hop le
    PARTIAL = "PARTIAL"         # Co tra loi nhung khong day du
    NO_INFO = "NO_INFO"         # Khong tim thay thong tin
    OUT_OF_SCOPE = "OUT_OF_SCOPE"  # Ngoai pham vi
    ERROR = "ERROR"             # Loi he thong


@dataclass
class VerifiedQuote:
    quote: str              # Trich dan trong cau tra loi
    source_chunk: str       # Chunk ID chua trich dan
    similarity: float       # Do tuong dong (0-1)
    matched_text: str       # Doan text khop trong chunk
    is_valid: bool          # Trich dan hop le hay khong


@dataclass
class VerificationResult:
    status: str                     # Status code
    verified_quotes: List[VerifiedQuote]  # Cac trich dan da xac minh
    valid_count: int                # So trich dan hop le
    total_quotes: int               # Tong so trich dan
    confidence: float               # Do tin cay sau xac minh
    details: Dict                   # Chi tiet


# =============================================================================
# Quote Verifier
# =============================================================================

class QuoteVerifier:
    def __init__(self, similarity_threshold: float = 0.7):
        """
        Args:
            similarity_threshold: Nguong do tuong dong de coi la hop le (0-1)
        """
        self.threshold = similarity_threshold

    def verify(self, answer_text: str, quotes: List[str],
               chunks: List[Dict], query_type: str = "E",
               verbose: bool = False) -> VerificationResult:
        """
        Xac minh cac trich dan trong cau tra loi

        Args:
            answer_text: Cau tra loi tu LLM
            quotes: Cac trich dan duoc trich xuat
            chunks: Cac chunks da dung lam context
            query_type: Loai query (A-F)
            verbose: In chi tiet

        Returns:
            VerificationResult
        """
        if verbose:
            print(f"\n[Quote Verification] Verifying {len(quotes)} quotes...")

        # Kiem tra out-of-scope
        if query_type == "F":
            return VerificationResult(
                status=StatusCode.OUT_OF_SCOPE,
                verified_quotes=[],
                valid_count=0,
                total_quotes=0,
                confidence=0.0,
                details={"reason": "Query is out of scope"}
            )

        # Kiem tra khong co chunks
        if not chunks:
            return VerificationResult(
                status=StatusCode.NO_INFO,
                verified_quotes=[],
                valid_count=0,
                total_quotes=0,
                confidence=0.0,
                details={"reason": "No chunks available"}
            )

        # Kiem tra cau tra loi rong hoac loi
        if not answer_text or answer_text.startswith("[ERROR]"):
            return VerificationResult(
                status=StatusCode.ERROR,
                verified_quotes=[],
                valid_count=0,
                total_quotes=0,
                confidence=0.0,
                details={"reason": "Empty or error response"}
            )

        # Kiem tra "khong tim thay" trong cau tra loi
        no_info_phrases = [
            "không tìm thấy thông tin",
            "không có thông tin",
            "không tìm thấy trong tài liệu"
        ]
        for phrase in no_info_phrases:
            if phrase in answer_text.lower():
                return VerificationResult(
                    status=StatusCode.NO_INFO,
                    verified_quotes=[],
                    valid_count=0,
                    total_quotes=0,
                    confidence=0.3,
                    details={"reason": "Answer indicates no information found"}
                )

        # Xac minh tung quote
        verified_quotes = []
        for quote in quotes:
            vq = self._verify_single_quote(quote, chunks)
            verified_quotes.append(vq)

            if verbose:
                status = "VALID" if vq.is_valid else "INVALID"
                print(f"  [{status}] \"{quote[:40]}...\" "
                      f"(similarity={vq.similarity:.2f})")

        # Tinh toan ket qua
        valid_count = sum(1 for vq in verified_quotes if vq.is_valid)
        total_quotes = len(quotes)

        # Xac dinh status
        if total_quotes == 0:
            # Khong co trich dan - van co the OK neu tra loi co noi dung
            if len(answer_text) > 50:
                status = StatusCode.PARTIAL
                confidence = 0.6
            else:
                status = StatusCode.PARTIAL
                confidence = 0.4
        elif valid_count == total_quotes:
            status = StatusCode.OK
            confidence = 0.9
        elif valid_count > 0:
            status = StatusCode.PARTIAL
            confidence = 0.5 + (valid_count / total_quotes) * 0.3
        else:
            status = StatusCode.PARTIAL
            confidence = 0.4

        return VerificationResult(
            status=status,
            verified_quotes=verified_quotes,
            valid_count=valid_count,
            total_quotes=total_quotes,
            confidence=confidence,
            details={
                "valid_ratio": valid_count / total_quotes if total_quotes > 0 else 0,
                "threshold": self.threshold
            }
        )

    def _verify_single_quote(self, quote: str, chunks: List[Dict]) -> VerifiedQuote:
        """Xac minh mot trich dan"""
        best_match = None
        best_similarity = 0.0
        best_chunk_id = ""
        best_matched_text = ""

        # Chuan hoa quote
        quote_normalized = self._normalize(quote)

        for chunk in chunks:
            chunk_text = chunk.get('text', '')
            chunk_id = chunk.get('chunk_id', chunk.get('id', ''))

            # Tim doan text khop nhat trong chunk
            similarity, matched = self._find_best_match(quote_normalized, chunk_text)

            if similarity > best_similarity:
                best_similarity = similarity
                best_chunk_id = chunk_id
                best_matched_text = matched

        is_valid = best_similarity >= self.threshold

        return VerifiedQuote(
            quote=quote,
            source_chunk=best_chunk_id,
            similarity=best_similarity,
            matched_text=best_matched_text,
            is_valid=is_valid
        )

    def _normalize(self, text: str) -> str:
        """Chuan hoa text de so sanh"""
        # Lowercase, bo dau cau thua, gop khoang trang
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _find_best_match(self, quote: str, chunk_text: str) -> Tuple[float, str]:
        """Tim doan text khop nhat trong chunk"""
        chunk_normalized = self._normalize(chunk_text)

        # Neu quote ngan, tim exact match
        if len(quote) < 20:
            if quote in chunk_normalized:
                return 1.0, quote
            else:
                return SequenceMatcher(None, quote, chunk_normalized).ratio(), ""

        # Sliding window de tim doan khop nhat
        quote_len = len(quote)
        best_ratio = 0.0
        best_match = ""

        # Duyet qua chunk voi window size = quote_len * 1.5
        window_size = int(quote_len * 1.5)
        step = max(1, quote_len // 4)

        for i in range(0, len(chunk_normalized) - quote_len + 1, step):
            window = chunk_normalized[i:i + window_size]
            ratio = SequenceMatcher(None, quote, window).ratio()

            if ratio > best_ratio:
                best_ratio = ratio
                best_match = chunk_text[i:i + window_size]

        return best_ratio, best_match


# =============================================================================
# Convenience Functions
# =============================================================================

def verify_quotes(answer_text: str, quotes: List[str],
                  chunks: List[Dict], query_type: str = "E",
                  verbose: bool = False) -> VerificationResult:
    """
    Convenience function de xac minh trich dan

    Usage:
        result = verify_quotes(answer, quotes, chunks)
        print(result.status, result.confidence)
    """
    verifier = QuoteVerifier()
    return verifier.verify(answer_text, quotes, chunks, query_type, verbose)


def determine_status(answer_text: str, quotes: List[str],
                     chunks: List[Dict], query_type: str,
                     entities: List[Dict] = None) -> Tuple[str, float, Dict]:
    """
    Xac dinh status code va confidence cho cau tra loi

    Returns:
        (status, confidence, details)
    """
    result = verify_quotes(answer_text, quotes, chunks, query_type)

    details = {
        "verified_quotes": result.valid_count,
        "total_quotes": result.total_quotes,
        "query_type": query_type,
        "chunks_used": len(chunks),
        "entities_found": len(entities) if entities else 0
    }

    return result.status, result.confidence, details


# =============================================================================
# Test
# =============================================================================

def test_quote_verification():
    """Test quote verification"""
    print("=" * 70)
    print("T5.6 & T5.7: TEST QUOTE VERIFICATION & STATUS CODES")
    print("=" * 70)

    verifier = QuoteVerifier(similarity_threshold=0.7)

    # Test case 1: Quote hop le
    print("\n[Test 1] Valid quote")
    chunks = [
        {"chunk_id": "chunk_1", "text": "Hồ Chí Minh là lãnh tụ vĩ đại của dân tộc Việt Nam. Người đã sáng lập Đảng Cộng sản Việt Nam."},
        {"chunk_id": "chunk_2", "text": "Tư tưởng Hồ Chí Minh là hệ thống quan điểm toàn diện."}
    ]
    quotes = ["Hồ Chí Minh là lãnh tụ vĩ đại của dân tộc Việt Nam"]
    answer = 'Theo tài liệu, "Hồ Chí Minh là lãnh tụ vĩ đại của dân tộc Việt Nam".'

    result = verifier.verify(answer, quotes, chunks, query_type="A", verbose=True)
    print(f"  Status: {result.status}")
    print(f"  Confidence: {result.confidence:.2f}")
    print(f"  Valid: {result.valid_count}/{result.total_quotes}")

    # Test case 2: Quote khong hop le
    print("\n[Test 2] Invalid quote (fabricated)")
    quotes_fake = ["Hồ Chí Minh sinh năm 1900 tại Hà Nội"]
    answer_fake = 'Theo tài liệu, "Hồ Chí Minh sinh năm 1900 tại Hà Nội".'

    result2 = verifier.verify(answer_fake, quotes_fake, chunks, query_type="A", verbose=True)
    print(f"  Status: {result2.status}")
    print(f"  Confidence: {result2.confidence:.2f}")
    print(f"  Valid: {result2.valid_count}/{result2.total_quotes}")

    # Test case 3: Khong tim thay thong tin
    print("\n[Test 3] No information found")
    answer_no_info = "Không tìm thấy thông tin trong tài liệu về vấn đề này."

    result3 = verifier.verify(answer_no_info, [], chunks, query_type="A", verbose=True)
    print(f"  Status: {result3.status}")
    print(f"  Confidence: {result3.confidence:.2f}")

    # Test case 4: Out of scope
    print("\n[Test 4] Out of scope query")
    result4 = verifier.verify("", [], [], query_type="F", verbose=True)
    print(f"  Status: {result4.status}")
    print(f"  Confidence: {result4.confidence:.2f}")

    # Test case 5: Partial match
    print("\n[Test 5] Partial quote match")
    quotes_partial = [
        "Hồ Chí Minh là lãnh tụ vĩ đại",  # Match
        "Người sinh ra tại Nghệ An"       # No match
    ]
    answer_partial = 'Theo tài liệu, "Hồ Chí Minh là lãnh tụ vĩ đại" và "Người sinh ra tại Nghệ An".'

    result5 = verifier.verify(answer_partial, quotes_partial, chunks, query_type="A", verbose=True)
    print(f"  Status: {result5.status}")
    print(f"  Confidence: {result5.confidence:.2f}")
    print(f"  Valid: {result5.valid_count}/{result5.total_quotes}")

    print("\n" + "=" * 70)
    print("STATUS CODE SUMMARY")
    print("=" * 70)
    print(f"""
Status Codes:
- OK          : Tra loi thanh cong, trich dan hop le
- PARTIAL     : Co tra loi nhung khong day du hoac trich dan sai
- NO_INFO     : Khong tim thay thong tin
- OUT_OF_SCOPE: Cau hoi ngoai pham vi
- ERROR       : Loi he thong
""")

    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_quote_verification()
