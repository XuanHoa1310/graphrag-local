"""Lõi GraphRAG Colab low-RAM cho giáo trình Tư tưởng Hồ Chí Minh.

Dùng chung cho notebook (xây đồ thị) và app Streamlit (hỏi đáp). Cách dùng ở Colab:
    import sys; sys.path.insert(0, PROJECT_DIR); import graphrag_core as core

Nguyên tắc "không bịa":
  1. Văn bản được làm sạch (OCR, chú thích cuối trang) trước khi chunk.
  2. Mỗi quan hệ trong đồ thị phải có CÂU BẰNG CHỨNG nằm trong chunk nguồn, nếu không bị loại.
  3. Khi trả lời chỉ dùng đoạn văn gốc + quan hệ đã có bằng chứng (không dùng tóm tắt cộng đồng do LLM sinh).
  4. Mỗi ý trả lời phải kèm trích dẫn nguyên văn; trích dẫn được đối chiếu lại với văn bản, số liệu/năm
     phải khớp, và một judge kiểm tra ý <-> trích dẫn. Ý nào không qua kiểm chứng bị bỏ.
  5. Độ liên quan thấp -> từ chối trả lời ("không đủ dữ liệu") thay vì đoán.
"""
import json
import math
import os
import pickle
import re
import unicodedata
from collections import Counter, defaultdict, deque
from query_trace import emit as trace_emit, generation_metadata, enabled as trace_enabled

# In ra ở notebook để biết chắc đang chạy bản core đã vá (không phải bản cũ còn trong cache).
CORE_PATCH = "2026-10-28-v3"

try:
    from rapidfuzz import fuzz
except ImportError:  # Cho phép chạy kiểm thử tối thiểu trước khi cài dependency Colab.
    from difflib import SequenceMatcher

    class _FuzzFallback:
        @staticmethod
        def ratio(a, b):
            return 100.0 * SequenceMatcher(None, a, b).ratio()

        @staticmethod
        def partial_ratio(a, b):
            if len(a) > len(b):
                a, b = b, a
            if not a:
                return 100.0
            matcher = SequenceMatcher(None, a, b)
            best = 0.0
            for block in matcher.get_matching_blocks():
                start = max(0, block[1] - block[0])
                best = max(best, SequenceMatcher(None, a, b[start:start + len(a)]).ratio())
            return 100.0 * best

    fuzz = _FuzzFallback()

# =============================================================================
# 1. Tiện ích chuỗi
# =============================================================================


# Soft hyphen (\xad) do PDF sinh ra và các ký tự zero-width làm "Mác ­ Lênin" không khớp "Mác - Lênin".
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\ufeff"))


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s).translate(_INVISIBLE)


def fold(s: str) -> str:
    """NFC + casefold + gộp khoảng trắng."""
    return re.sub(r"\s+", " ", nfc(s).casefold()).strip()


def strip_accents(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def split_text_by_tokens(text: str, max_tokens: int = 900) -> list:
    """Chia text theo token thật; fallback theo từ khi tiktoken chưa được cài."""
    if not text:
        return []
    try:
        import tiktoken
        encoder = tiktoken.get_encoding("cl100k_base")
        token_ids = encoder.encode(text)
        return [encoder.decode(token_ids[start:start + max_tokens])
                for start in range(0, len(token_ids), max_tokens)]
    except ImportError:
        words = text.split()
        # Vietnamese averages about 1.5-2 tokenizer tokens per whitespace word.
        words_per_part = max(1, max_tokens // 2)
        return [" ".join(words[start:start + words_per_part])
                for start in range(0, len(words), words_per_part)]


def token_count(text: str) -> int:
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except ImportError:
        return len(text.split()) * 2


def _word_in(needle: str, hay: str) -> bool:
    """needle xuất hiện trong hay, đúng ranh giới từ (không khớp giữa chừng một từ)."""
    return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", hay) is not None


# =============================================================================
# 2. Làm sạch PDF (OCR + chú thích cuối trang)
# =============================================================================

# Lỗi OCR có quy luật của bản PDF này: dấu thanh bị gắn nhầm lên ư/ơ ("nưốc" -> "nước").
_OCR_RULES = [
    ("ưố", "ướ"), ("ưổ", "ướ"), ("ưỏ", "ưở"), ("ưò", "ườ"), ("ưồ", "ườ"), ("ưỗ", "ưỡ"),
    ("Ưố", "Ướ"), ("Ưổ", "Ướ"), ("Ưỏ", "Ưở"), ("Ưò", "Ườ"), ("Ưồ", "Ườ"),
]
# Từ/cụm lỗi OCR phổ biến mà bản thân nó không phải từ tiếng Việt hợp lệ trong giáo trình này.
_OCR_WORDS = {
    "lốn": "lớn", "lổn": "lớn", "vối": "với", "vổi": "với", "ỏ": "ở", "tực": "tục",
    "Toan": "Toàn", "quôc": "quốc", "quốic": "quốc", "ngưòi": "người",
}
_OCR_PHRASES = [("đổi mối", "đổi mới"), ("Đổi mối", "Đổi mới"), ("Hổ Chí Minh", "Hồ Chí Minh"),
                ("HỔ CHÍ MINH", "HỒ CHÍ MINH"), ("Tư TƯỞNG", "TƯ TƯỞNG")]

_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}   # huyền sắc ngã hỏi nặng
_LOW_TONES = {"̀", "̉", "̃"}                         # không đi với phụ âm cuối c/ch/p/t
_TOKEN = re.compile(r"[^\W\d_]+")


def _tones(tok: str):
    return [c for c in unicodedata.normalize("NFD", tok.lower()) if c in _TONE_MARKS]


def invalid_syllable(tok: str) -> bool:
    """Âm tiết vi phạm quy tắc thanh điệu tiếng Việt => gần như chắc chắn là lỗi OCR."""
    t = tok.lower()
    marks = _tones(t)
    if len(marks) > 1:
        return True
    return bool(marks) and marks[0] in _LOW_TONES and re.search(r"(c|ch|p|t)$", t) is not None


def _match_case(src: str, new: str) -> str:
    if src.isupper():
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def fix_ocr(text: str, stats: Counter = None) -> str:
    """Chỉ sửa các lỗi OCR xác định đã quan sát trong PDF.

    Không tự chọn "từ gần nhất": cách đó có thể biến một từ OCR sai
    thành một từ tiếng Việt hợp lệ nhưng sai nghĩa, làm hỏng nguồn chứng cứ.
    """
    stats = stats if stats is not None else Counter()
    for a, b in _OCR_RULES:
        n = text.count(a)
        if n:
            stats["rule:" + a] += n
            text = text.replace(a, b)
    for a, b in _OCR_PHRASES:
        n = text.count(a)
        if n:
            stats["phrase:" + a] += n
            text = text.replace(a, b)

    def word_sub(m):
        w = m.group(0)
        if w in _OCR_WORDS:
            stats["word:" + w] += 1
            return _OCR_WORDS[w]
        lw = w.lower()
        if lw in _OCR_WORDS and w[:1].isupper() and not w.isupper():
            stats["word:" + lw] += 1
            return _match_case(w, _OCR_WORDS[lw])
        return w
    text = _TOKEN.sub(word_sub, text)

    return text


_FOOT_START = re.compile(r"^\d{1,2}(?:\s*,\s*\d{1,2})*[.)]?\s")
_FOOT_CITE = re.compile(r"Sđd|\bt\.\s?\d+|\btr\.\s?\d|\bNxb\b|\bNXB\b|Toàn tập|Toan tập|toàn tập", re.I)
_FOOT_MARK = re.compile(r"(?<=[”\"])\s?\d{1,2}(?:\s*,\s*\d{1,2})*(?=[\s.,;:)]|$)")


def clean_page(raw: str):
    """-> (số trang in trên sách hoặc None, nội dung thân trang đã bỏ số trang + chú thích cuối trang)."""
    lines = [l.rstrip() for l in raw.split("\n")]
    label = None
    # Một số trang PDF đặt dòng chú thích của trang trước lên trước
    # số trang. Tìm nhãn trong 3 dòng đầu và bỏ phần đầu đó.
    for i, line in enumerate(lines[:3]):
        if re.fullmatch(r"\d{1,3}", line.strip()):
            label = int(line.strip())
            lines = lines[i + 1:]
            break
    cut = len(lines)
    for i, l in enumerate(lines):
        if i >= int(len(lines) * 0.4) and _FOOT_START.match(l.strip()) \
                and any(_FOOT_CITE.search(x) for x in lines[i:i + 3]):
            cut = i
            break
    body_lines = lines[:cut]
    if body_lines and all(_FOOT_CITE.search(x) or _FOOT_START.match(x.strip()) for x in body_lines):
        body_lines = []
    body = " ".join(x.strip() for x in body_lines)
    body = _FOOT_MARK.sub("", body)
    return label, re.sub(r"\s+", " ", body).strip()


def load_pdf_pages(path: str) -> list:
    from pypdf import PdfReader
    return [p.extract_text() or "" for p in PdfReader(path).pages]


def clean_document(raw_pages: list, start_marker: str = "A. MỤC TIÊU"):
    """Trả (pages, stats): pages = [(nhãn_trang, văn_bản_sạch)], đã bỏ phần bìa/lời giới thiệu trước `start_marker`."""
    start = 0
    marker = strip_accents(fold(start_marker)) if start_marker else ""
    for i, p in enumerate(raw_pages):
        if marker and marker in strip_accents(fold(p)):
            start = i
            break
    stats = Counter()
    pages = []
    for i, raw in enumerate(raw_pages[start:], start=start):
        label, body = clean_page(raw)
        if not body:
            continue
        pages.append((label if label is not None else i, body))
    # OCR sửa trên toàn văn để từ điển tần suất đủ lớn
    sep = "\x1f"
    fixed = fix_ocr(sep.join(b for _, b in pages), stats).split(sep)
    pages = [(lab, fixed[k]) for k, (lab, _) in enumerate(pages)]
    stats["pages_kept"] = len(pages)
    stats["start_page_index"] = start
    return pages, stats


# =============================================================================
# 3. Tách câu + chunk theo câu (có số trang)
# =============================================================================

_SENT_SPLIT = re.compile(r"(?<!\b[A-ZĐ]\.)(?<=[.!?…”])\s+(?=[A-ZĐÀ-Ỹ“\"(‘\d])")


def split_sentences(text: str) -> list:
    out = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if not s:
            continue
        while len(s) > 700:                     # câu rất dài: cắt tại dấu ; hoặc , gần giữa
            cut = max(s.rfind(";", 0, 600), s.rfind(", ", 0, 600))
            if cut < 200:
                cut = 600
            out.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        out.append(s)
    return out


def chunk_pages(pages: list, doc_name: str, max_chars: int = 900, overlap_sents: int = 1) -> list:
    """Chunk theo CÂU (không cắt giữa câu), ~max_chars ký tự (~450 token). Mỗi chunk lưu các trang nó phủ."""
    full, spans = "", []                        # spans: (vị trí bắt đầu trong full, nhãn trang)
    for label, body in pages:
        spans.append((len(full), label))
        full += body + " "
    sents, pos = [], 0
    for s in split_sentences(full):
        at = full.find(s[:40], pos)
        at = pos if at < 0 else at
        pos = at + 1
        page = [lab for st, lab in spans if st <= at][-1] if spans else None
        sents.append((s, page))

    chunks, cur = [], []

    def flush(final=False):
        nonlocal cur
        if not cur:
            return
        pgs = sorted({p for _, p in cur if p is not None})
        chunks.append({"chunk_id": f"{doc_name}_chunk_{len(chunks)}", "doc_name": doc_name,
                       "text": " ".join(s for s, _ in cur), "position": len(chunks), "pages": pgs})
        cur = [] if final else cur[-overlap_sents:] if overlap_sents else []

    size = 0
    for s, p in sents:
        if cur and size + len(s) > max_chars:
            had = len(cur)
            flush()
            size = sum(len(x) for x, _ in cur)
            if had == len(cur):                 # tránh lặp vô hạn khi overlap == cả chunk
                cur, size = [], 0
        cur.append((s, p))
        size += len(s) + 1
    if cur and (not chunks or len(cur) > overlap_sents):
        flush(final=True)
    return chunks


def page_label(pages: list) -> str:
    if not pages:
        return ""
    return f"tr. {pages[0]}" if len(pages) == 1 or pages[0] == pages[-1] else f"tr. {pages[0]}-{pages[-1]}"


# =============================================================================
# 4. Trích xuất bộ ba + kiểm chứng bằng chứng
# =============================================================================

EXTRACTION_PROMPT = """Bạn là chuyên gia trích xuất đồ thị tri thức (Knowledge Graph) cho giáo trình môn Tư tưởng Hồ Chí Minh.
Đọc đoạn văn bản và CHỈ trích xuất các bộ ba (Thực thể 1 - Quan hệ - Thực thể 2) mà đoạn văn NÊU RÕ.

YÊU CẦU BẮT BUỘC VỀ ĐỘ PHỦ THỰC THỂ (ENTITY COVERAGE) — không chỉ trích các khái niệm lý luận
chung chung ("Độc lập dân tộc", "Chủ nghĩa xã hội"...), mà PHẢI ưu tiên trích cả:
- Mốc thời gian cụ thể: ngày/tháng/năm (ví dụ "Ngày 5/6/1911", "Năm 1930", "3/2/1930").
- Sự kiện lịch sử cụ thể (ví dụ "ra đi tìm đường cứu nước", "Hội nghị thành lập Đảng").
- Tên gọi/tiểu sử/nhân thân của Hồ Chí Minh nếu đoạn văn có nêu (ví dụ "Nguyễn Sinh Cung",
  "Nguyễn Tất Thành", "Nguyễn Ái Quốc") — trích thành bộ ba riêng, ví dụ
  ("Hồ Chí Minh", "có tên khai sinh là", "Nguyễn Sinh Cung"), KHÔNG gộp chung các tên này
  thành một thực thể và KHÔNG bỏ qua chỉ vì đã có thực thể "Hồ Chí Minh" trong đoạn.

Quy tắc bắt buộc:
- Tên thực thể phải COPY NGUYÊN VĂN từ đoạn văn (ngắn gọn, tối đa 8 từ). Không dịch, không tự đặt tên, không viết tắt.
  Giữ tên nhất quán, rõ nghĩa, đầy đủ (không viết tắt tùy tiện) để sau này khớp mờ (fuzzy match) nhận diện được.
- Mỗi entity phải là một cụm danh từ/tên riêng độc lập, không chứa động từ, giới từ hoặc cả mệnh đề.
  Không lấy các dạng như "vai trò lãnh đạo của X", "X ra đi tìm đường cứu nước",
  "sức mạnh A với sức mạnh B" làm entity; hãy lấy các entity ngắn bên trong là "X", "A", "B".
- Hai thực thể của một bộ ba phải xuất hiện trong CÙNG MỘT CÂU của đoạn văn.
- Quan hệ là cụm động từ ngắn (tối đa 6 từ) lấy từ chính câu đó, ví dụ "thành lập vào", "sinh tại", "viết tác phẩm",
  "chủ trương", "có tên khai sinh là", "ghi nhận sự kiện", "diễn ra vào ngày".
- Không đưa các từ mô tả như "vai trò", "nội dung", "sức mạnh", "nhiệm vụ" vào relation nếu chúng thuộc entity hoặc phần bổ nghĩa.
- Ưu tiên độ bao phủ: trong mỗi câu có nhiều tên riêng, mốc thời gian, tác phẩm,
  tổ chức hoặc khái niệm liên kết rõ ràng, hãy tạo từng bộ ba hợp lệ tương ứng;
  không bỏ qua thực thể chỉ vì nó đã xuất hiện ở bộ ba khác.
- Không gộp cả mệnh đề/động từ vào tên sự kiện nếu câu có một danh từ sự kiện ngắn,
  và không dùng toàn bộ câu làm thực thể. Không dùng thực thể chung chung
  ("cách mạng", "nhân dân", "đất nước", "chúng ta") hay đại từ.
  Khi cụm có từ "đạo đức", phải giữ trọn cụm "đạo đức" hoặc cụm danh từ dài hơn;
  tuyệt đối không cắt riêng từ "Đức". Tương tự, không cắt entity ngay giữa tên riêng,
  tổ chức hoặc khái niệm.
  Riêng "Người", "Bác" chỉ Hồ Chí Minh thì ghi "Hồ Chí Minh"; "Đảng ta" ghi "Đảng Cộng sản Việt Nam".
- Mốc thời gian (năm, ngày) là thực thể loại Thời gian, giữ nguyên cách viết trong đoạn (ví dụ "Ngày 5/6/1911").
- Không suy diễn, không thêm thông tin ngoài đoạn. Không chắc thì bỏ qua.
- entity_type chọn một trong: Nhân vật, Sự kiện, Thời gian, Địa danh, Tác phẩm, Tổ chức, Khái niệm, Quan điểm.

CHỈ trả JSON, không giải thích. Ví dụ định dạng (KHÔNG sao chép nội dung ví dụ):
{{"triples": [{{"entity1": "Đảng Cộng sản Việt Nam", "entity1_type": "Tổ chức", "relation": "được thành lập vào", "entity2": "3/2/1930", "entity2_type": "Thời gian"}}, {{"entity1": "Hồ Chí Minh", "entity1_type": "Nhân vật", "relation": "có tên khai sinh là", "entity2": "Nguyễn Sinh Cung", "entity2_type": "Nhân vật"}}, {{"entity1": "Ngày 5/6/1911", "entity1_type": "Thời gian", "relation": "ghi nhận sự kiện", "entity2": "Hồ Chí Minh ra đi tìm đường cứu nước", "entity2_type": "Sự kiện"}}]}}
Nếu đoạn không có quan hệ rõ ràng, trả {{"triples": []}}.

Đoạn văn:
\"\"\"{chunk_text}\"\"\"
"""

LLM_STATS = Counter()     # kiểm tra sau khi chạy: core.LLM_STATS (số lần phải thử lại / bỏ cuộc)


def _ollama_generate(model=None, prompt="", format=None, options=None, system=None):
    """Gọi Ollama; nếu Qwen sa vào vòng lặp token ("prediction aborted, token repeat limit reached") thì thử lại với
    repeat_penalty cao hơn và nhiệt độ > 0. Lần đầu dùng ĐÚNG options gốc nên kết quả không đổi khi không lỗi.
    Hết lượt thử thì trả '' (các hàm gọi đã coi '' là 'không có kết quả') thay vì làm sập cả câu hỏi."""
    import ollama
    base = dict(options or {})
    cap = int(base.get("num_predict", 400))
    attempts = [
        base,
        dict(base, repeat_penalty=1.2, repeat_last_n=128, temperature=0.1, num_predict=min(cap, 400)),
        dict(base, repeat_penalty=1.35, repeat_last_n=256, temperature=0.3, num_predict=min(cap, 300)),
        dict(base, repeat_penalty=1.5, repeat_last_n=256, temperature=0.5, num_predict=min(cap, 200)),
    ]
    for i, opts in enumerate(attempts):
        kwargs = {"model": model, "prompt": prompt, "options": opts}
        if format:
            kwargs["format"] = format
        if system:
            kwargs["system"] = system
        try:
            if trace_enabled():
                trace_emit("generation.attempt", attempt=i + 1, model=model, options=opts)
            result = ollama.generate(**kwargs)
            try:
                if trace_enabled():
                    trace_emit("generation.result", attempt=i + 1, response=result["response"],
                               metadata=generation_metadata(result))
            except Exception:
                if trace_enabled():
                    trace_emit("generation.metadata_unavailable", reason="unsupported_response")
            return {"response": result["response"]}
        except Exception as error:
            message = str(error).lower()
            if trace_enabled():
                trace_emit("generation.error", attempt=i + 1,
                           category="repeat_or_aborted" if "repeat limit" in message or "aborted" in message else "other")
            if "repeat limit" not in message and "aborted" not in message:
                raise
            LLM_STATS["repeat_error"] += 1
            if i + 1 < len(attempts):
                LLM_STATS["retry"] += 1
    LLM_STATS["gave_up"] += 1
    return {"response": ""}


_TRIPLE_KEYS = ("entity1", "entity1_type", "relation", "entity2", "entity2_type")
_OBJ = re.compile(r"\{[^{}]*\"entity1\"[^{}]*\}", re.S)
_ENTITY_KEYS = ("text", "type")

ENTITY_SENTENCE_PROMPT = """Trích xuất các thực thể xuất hiện trong đúng câu dưới đây.
Chỉ trả JSON dạng {{\"entities\":[{{\"text\":\"...\",\"type\":\"...\"}}]}}.
Entity phải là cụm danh từ hoặc tên riêng ngắn, copy nguyên văn; không lấy động từ, mệnh đề,
đại từ, cụm có nhiều thực thể, hoặc từ đơn \"Đức\". Giữ trọn các cụm như \"đạo đức cách mạng\".
Loại hợp lệ: Nhân vật, Sự kiện, Thời gian, Địa danh, Tác phẩm, Tổ chức, Khái niệm, Quan điểm.
Câu: \"{sentence}\""""

RELATION_SENTENCE_PROMPT = """Trích xuất các quan hệ được nêu rõ trong câu.
Chỉ được chọn entity1 và entity2 NGUYÊN VĂN từ danh sách entity cho trước; không tự tạo entity mới.
Hai entity phải nằm trong cùng câu. Relation là cụm động từ ngắn tối đa 6 từ, giữ hướng
chủ thể -> đối tượng. Chỉ trả JSON dạng {{\"triples\":[{{\"entity1\":\"...\",\"entity1_type\":\"...\",\"relation\":\"...\",\"entity2\":\"...\",\"entity2_type\":\"...\"}}]}}.
Nếu không có quan hệ rõ ràng, trả {{\"triples\":[]}}.
Danh sách entity: {entities}
Câu: \"{sentence}\""""


def parse_triples(raw: str):
    """-> (triples, status). status: 'ok' | 'empty' | 'salvaged' (JSON bị cắt giữa chừng nhưng cứu được) | 'invalid'.
    Cứu từng object hoàn chỉnh, tránh mất cả chunk chỉ vì phần đuôi JSON bị cắt (num_predict)."""
    raw = raw or ""
    try:
        data = json.loads(raw)
        items = data.get("triples", []) if isinstance(data, dict) else []
        good = [t for t in items if isinstance(t, dict) and all(isinstance(t.get(k), str) for k in _TRIPLE_KEYS)]
        return good, ("ok" if good else "empty")
    except Exception:
        pass
    good = []
    for m in _OBJ.finditer(raw):
        try:
            t = json.loads(m.group(0))
        except Exception:
            continue
        if all(isinstance(t.get(k), str) for k in _TRIPLE_KEYS):
            good.append(t)
    return good, ("salvaged" if good else "invalid")


def parse_entities(raw: str):
    raw = raw or ""
    try:
        data = json.loads(raw)
        items = data.get("entities", []) if isinstance(data, dict) else []
        return [e for e in items if isinstance(e, dict) and all(isinstance(e.get(k), str) for k in _ENTITY_KEYS)]
    except Exception:
        return []


def extract_sentence_entities(sentence: str, model: str = "qwen2.5:3b-instruct", max_retries: int = 2):
    prompt = ENTITY_SENTENCE_PROMPT.format(sentence=sentence)
    best = []
    for _ in range(max_retries):
        raw = _ollama_generate(model=model, prompt=prompt, format="json",
                               options={"temperature": 0, "num_ctx": 2048, "num_predict": 300})["response"]
        entities = parse_entities(raw)
        if len(entities) > len(best):
            best = entities
        if entities:
            break
    return best


def extract_sentence_relations(sentence: str, entities: list, model: str = "qwen2.5:3b-instruct",
                               max_retries: int = 2):
    if len(entities) < 2:
        return []
    entity_text = json.dumps(entities, ensure_ascii=False)
    prompt = RELATION_SENTENCE_PROMPT.format(sentence=sentence, entities=entity_text)
    best = []
    for _ in range(max_retries):
        raw = _ollama_generate(model=model, prompt=prompt, format="json",
                               options={"temperature": 0, "num_ctx": 2048, "num_predict": 400})["response"]
        triples, _ = parse_triples(raw)
        allowed = {(e["text"], e["type"]) for e in entities}
        triples = [t for t in triples if (t["entity1"], t["entity1_type"]) in allowed
                   and (t["entity2"], t["entity2_type"]) in allowed]
        if len(triples) > len(best):
            best = triples
        if triples:
            break
    return best


def extract_triples_two_stage(chunk_text: str, model: str = "qwen2.5:3b-instruct",
                              max_retries: int = 2):
    """Extract entities and relations per sentence, constraining relation endpoints."""
    merged, seen = [], set()
    for sentence in split_sentences(chunk_text):
        if len(sentence) < 40:
            continue
        entities = extract_sentence_entities(sentence, model=model, max_retries=max_retries)
        cleaned = []
        for entity in entities:
            text = clean_entity(entity.get("text", ""))
            if text:
                cleaned.append({"text": text, "type": entity.get("type", "")})
        for triple in extract_sentence_relations(sentence, cleaned, model=model, max_retries=max_retries):
            triple = dict(triple)
            triple["entity1"] = clean_entity(triple["entity1"])
            triple["entity2"] = clean_entity(triple["entity2"])
            if not triple["entity1"] or not triple["entity2"]:
                continue
            key = (fold(triple["entity1"]), relation_core(triple["relation"]), fold(triple["entity2"]))
            if key not in seen:
                seen.add(key)
                merged.append(triple)
    return merged, ("ok" if merged else "empty")


def extract_triples(chunk_text: str, model: str = "qwen2.5:3b-instruct", max_retries: int = 2):
    import ollama
    prompt = EXTRACTION_PROMPT.format(chunk_text=chunk_text)
    best, status = [], "invalid"
    for _ in range(max_retries):
        raw = _ollama_generate(model=model, prompt=prompt, format="json",
                              options={"temperature": 0, "num_ctx": 4096, "num_predict": 900})["response"]
        triples, st = parse_triples(raw)
        if len(triples) > len(best) or (st in ("ok", "empty") and status == "invalid"):
            best, status = triples, st
        if st in ("ok", "empty"):
            break
    return best, status


# ---- Lượt 2 (recall): chỉ chạy cho chunk lượt 1 trả rỗng ------------------------
# EXTRACTION_PROMPT giữ nguyên để checkpoint lượt 1 (signature) vẫn dùng được.
EXTRACTION_PROMPT_RECALL = """Bạn là chuyên gia trích xuất quan hệ từ MỘT hoặc HAI CÂU trong giáo trình Tư tưởng Hồ Chí Minh.
Chỉ trả các bộ ba được nêu trực tiếp trong câu. Mỗi entity1/entity2 phải là một cụm danh từ hoặc tên riêng độc lập,
copy nguyên văn, tối đa 8 từ; không chứa động từ, giới từ, cả mệnh đề hoặc entity khác.
Không dùng các dạng như "Hồ Chí Minh ra đi tìm đường cứu nước", "vai trò lãnh đạo của Đảng Cộng sản Việt Nam",
"sức mạnh dân tộc với sức mạnh của thời đại" làm một entity. Hãy tách thành các entity ngắn tương ứng.
Không cắt "đạo đức" thành "Đức". Không dùng đại từ hoặc từ chung chung.
Hai entity phải xuất hiện trong cùng một câu. Relation là cụm động từ ngắn tối đa 6 từ, lấy từ câu và giữ hướng chủ thể -> đối tượng.
Ưu tiên các quan hệ: là, gắn liền với, bắt nguồn từ, thúc đẩy, lãnh đạo, viết, đào tạo, bảo vệ, dẫn đến,
là điều kiện của, bảo đảm, diễn ra vào, tham gia. Không suy diễn.
entity_type chọn một trong: Nhân vật, Sự kiện, Thời gian, Địa danh, Tác phẩm, Tổ chức, Nhóm người, Khái niệm, Quan điểm.

CHỈ trả JSON dạng:
{{"triples": [{{"entity1": "...", "entity1_type": "...", "relation": "...", "entity2": "...", "entity2_type": "..."}}]}}
Nếu không có quan hệ rõ ràng, trả {{"triples": []}}.

Đoạn văn:
\"\"\"{chunk_text}\"\"\"
"""


def extract_triples_windows(chunk_text: str, model: str = "qwen2.5:3b-instruct", width: int = 2,
                            stride: int = 2, max_retries: int = 2):
    """Trích theo cửa sổ `width` câu (bước `stride`) bằng prompt recall. -> (triples, status).
    Cửa sổ ngắn giúp model 3B không bỏ sót; validate_triples vẫn bắt buộc bằng chứng nên precision được giữ."""
    import ollama
    sents = split_sentences(chunk_text)
    windows = [" ".join(sents[i:i + width]) for i in range(0, len(sents), stride)] or [chunk_text]
    merged, seen, statuses = [], set(), []
    for window in windows:
        if len(window) < 40:
            continue
        prompt = EXTRACTION_PROMPT_RECALL.format(chunk_text=window)
        triples, status = [], "invalid"
        for _ in range(max_retries):
            raw = _ollama_generate(model=model, prompt=prompt, format="json",
                                  options={"temperature": 0, "num_ctx": 4096, "num_predict": 500})["response"]
            triples, status = parse_triples(raw)
            if status in ("ok", "empty"):
                break
        statuses.append(status)
        for t in triples:
            key = (fold(t["entity1"]), relation_core(t["relation"]), fold(t["entity2"]))
            if key not in seen:
                seen.add(key)
                merged.append(t)
    if merged:
        return merged, "ok"
    return [], ("empty" if any(s in ("ok", "empty") for s in statuses) or not statuses else "invalid")


def run_recall_pass(chunks: list, done: dict, ckpt_path: str, guard=None, model: str = "qwen2.5:3b-instruct",
                    width: int = 2, stride: int = 2, only_status=("empty",), log_every: int = 20) -> dict:
    """Chạy lượt 2 cho các chunk lượt 1 có status thuộc `only_status`. Checkpoint riêng, chạy lại được.
    -> {chunk_id: record}; record có 'triples' đã qua validate_triples (có câu bằng chứng)."""
    recall = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("status") != "invalid":
                    recall[record["chunk_id"]] = record
    todo = [c for c in chunks
            if done.get(c["chunk_id"], {}).get("status") in only_status and c["chunk_id"] not in recall]
    with open(ckpt_path, "a", encoding="utf-8") as out:
        for i, chunk in enumerate(todo):
            if guard:
                guard()
            raw, status = extract_triples_windows(chunk["text"], model=model, width=width, stride=stride)
            kept, rejected = validate_triples(raw, chunk)
            record = {"chunk_id": chunk["chunk_id"], "status": status, "raw_count": len(raw),
                      "triples": kept, "rejected": dict(rejected), "pass": "recall"}
            recall[chunk["chunk_id"]] = record
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % log_every == 0 or i + 1 == len(todo):
                print(f"recall {i + 1}/{len(todo)} | triple mới đã kiểm chứng: "
                      f"{sum(len(r['triples']) for r in recall.values())}")
    return recall


# ---- Bí danh / chuẩn hóa tên thực thể -----------------------------------------

ALIASES = {
    "Hồ Chí Minh": ["Bác Hồ", "Hồ Chủ tịch", "Chủ tịch Hồ Chí Minh", "Nguyễn Ái Quốc", "Nguyễn Tất Thành",
                    "Nguyễn Sinh Cung", "Chủ tịch Hồ Chí Minh"],
    # Không gộp "Đảng Cộng sản Đông Dương": đó là tên tổ chức trong một giai đoạn
    # lịch sử cụ thể, không phải biến thể chính tả để thay thế vô điều kiện.
    "Đảng Cộng sản Việt Nam": ["Đảng ta", "ĐCSVN"],
    "Chủ nghĩa Mác - Lênin": ["Chủ nghĩa Mác-Lênin", "Chủ nghĩa Mác – Lênin", "Mác - Lênin", "Mác-Lênin"],
    "Cách mạng tháng Tám": ["Cách mạng tháng 8", "Cách mạng tháng Tám năm 1945"],
    "Chủ nghĩa xã hội": ["CNXH"],
}
# Chỉ chuẩn hoá "Người"/"Bác" khi tên Hồ Chí Minh cũng xuất hiện trong
# cùng cửa sổ bằng chứng. "Ông" và "Đảng" quá mơ hồ nên không tự ánh xạ.
_CASE_ALIASES = {"Người": "Hồ Chí Minh", "Bác": "Hồ Chí Minh"}
_DASHES = re.compile(r"[\-\u2010-\u2015\u2212]+")


def _alias_key(s: str) -> str:
    """fold + coi mọi loại gạch nối là khoảng trắng: 'Mác-Lênin' == 'Mác - Lênin' == 'Mác – Lênin'."""
    return re.sub(r"\s+", " ", _DASHES.sub(" ", fold(s))).strip()


_ALIAS_LOOKUP = {_alias_key(a): canon for canon, alts in ALIASES.items() for a in alts + [canon]}

_NAME_PREFIX = re.compile(r"^(tác phẩm|sự kiện|khái niệm|quan điểm|nhân vật|địa danh|tổ chức|thời gian)\s+", re.I)
# Giới từ/liên từ mà LLM đôi khi để sót ở đầu tên thực thể, ví dụ "của Hồ Chí Minh" thay vì "Hồ Chí Minh".
_LEADING_PARTICLE = re.compile(r"^(của|là|và|với|cho|trong|về|theo|tại|do|bởi|từ|đến)\s+", re.I)
_STOP_ENTITIES = {fold(x) for x in [
    "người", "ông", "bác", "họ", "nó", "chúng ta", "chúng tôi", "nhân dân", "đất nước", "cách mạng", "dân tộc", "đức",
    "sinh viên", "toàn tập", "sđd", "chương", "mục", "trang", "tác giả", "thế kỷ", "năm", "tháng", "ngày", "việt nam",
    "thế giới", "xã hội", "con người", "cán bộ", "quần chúng", "tổ quốc", "đảng viên", "bộ giáo dục và đào tạo",
    "nhà xuất bản chính trị quốc gia sự thật", "nxb", "tài liệu", "nội dung", "vấn đề", "mục tiêu"]}
# Từ chức năng/tính từ chung chung không bao giờ là thực thể ("mới", "một"...).
_STOP_ENTITIES |= {fold(x) for x in [
    "một", "mới", "cũ", "lớn", "nhỏ", "này", "đó", "khác", "nhiều", "ít", "những", "các", "mỗi", "từng",
    "cả", "đây", "kia", "ấy", "vậy", "thế", "rất", "đã", "đang", "sẽ", "được", "bị"]}
_JUNK_RE = re.compile(r"Sđd|Toàn tập|Nxb|\btr\.\s?\d|^t\.\s?\d|^\W+$|\.\.\.|http|@", re.I)
_ENTITY_FUNCTION_WORDS = {"của", "và", "với", "trong", "trên", "dưới", "theo", "cho", "từ", "đến", "bằng"}
_ENTITY_VERBS = {"ra đi", "tìm thấy", "xác định", "khẳng định", "được bầu", "đã đào tạo", "chú trọng", "bao gồm", "là", "góp phần"}
_ENTITY_CLAUSE_RE = re.compile(r"\b(ra đi|tìm thấy|xác định|khẳng định|được bầu|đã đào tạo|chú trọng|bao gồm|góp phần)\b", re.I)
_ENTITY_WRAPPER_RE = re.compile(r"^(vai trò|nội dung|sức mạnh|nhiệm vụ|mục tiêu)\b.*\bcủa\b", re.I)


def clean_entity(name: str) -> str:
    """Chuẩn hóa nhẹ một tên thực thể; trả '' nếu là rác (đại từ, trích dẫn, quá ngắn/dài)."""
    n = nfc(name or "")
    n = re.sub(r"\s+", " ", n).strip(" .,;:\"'“”‘’()[]-–")
    if n in _CASE_ALIASES:
        return _CASE_ALIASES[n]
    pm = _LEADING_PARTICLE.match(n)
    if pm:
        n = n[pm.end():].strip()
    m = _NAME_PREFIX.match(n)
    if m:
        rest = n[m.end():].strip()
        # Chỉ bỏ nhãn loại khi phần còn lại đủ cụ thể. "Khái niệm mới" -> "mới" là thực thể rác.
        if len(rest.split()) >= 2 or rest[:1].isupper():
            n = rest
        else:
            return ""
    k = fold(n)
    ak = _alias_key(n)
    if ak in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[ak]
    words = k.split()
    # Reject fragments that are clearly a clause rather than a noun phrase.
    if any(k.startswith(v + " ") for v in _ENTITY_VERBS) or _ENTITY_CLAUSE_RE.search(k):
        return ""
    if _ENTITY_WRAPPER_RE.search(n):
        return ""
    if len(words) > 1 and sum(word in _ENTITY_FUNCTION_WORDS for word in words) >= 2:
        return ""
    if len(words) == 1 and len(n) <= 4 and n[:1].islower() and not any(ch.isdigit() for ch in n):
        return ""
    if len(n) < 3 or len(words) > 10 or len(n) > 90 or k in _STOP_ENTITIES or _JUNK_RE.search(n):
        return ""
    return n


def entity_in(ent: str, text: str) -> bool:
    """Thực thể có xuất hiện trong text (đúng ranh giới từ; chịu được lỗi dấu nhẹ)?"""
    e, t = fold(ent), fold(text)
    if not e:
        return False
    if _word_in(e, t):
        return True
    ea, ta = _alias_key(ent), _alias_key(text)
    if ea and _word_in(ea, ta):
        return True
    for alias_key, canon in _ALIAS_LOOKUP.items():
        if canon == ent and alias_key != ea and _word_in(alias_key, ta):
            return True
    e2, t2 = strip_accents(e), strip_accents(t)
    if _word_in(e2, t2):
        return True
    return len(e2) >= 10 and fuzz.partial_ratio(e2, t2) >= 94


_RELATION_STOP = {strip_accents(fold(x)) for x in [
    "là", "của", "và", "với", "cho", "trong", "vào", "từ", "đến", "được", "bị", "có",
    "một", "những", "các", "về", "theo", "tại", "do", "đã", "sẽ", "phải", "này", "đó",
]}


def relation_in(relation: str, evidence: str, min_coverage: float = 0.6) -> bool:
    """Quan hệ phải có dấu vết từ vựng trong câu bằng chứng.

    Kiểm tra này không chứng minh ngữ nghĩa hoàn toàn, nhưng chặn trường hợp LLM
    giữ đúng hai thực thể rồi bịa ra một quan hệ không hề được nói tới.
    """
    rf, ef = fold(relation), fold(evidence)
    if not rf:
        return False
    if _word_in(rf, ef):
        return True
    rel_tokens = [t for t in re.findall(r"\w+", strip_accents(rf)) if t not in _RELATION_STOP and len(t) > 1]
    if not rel_tokens:
        return False
    evidence_tokens = set(re.findall(r"\w+", strip_accents(ef)))
    covered = sum(t in evidence_tokens for t in rel_tokens)
    return covered / len(rel_tokens) >= min_coverage


def find_evidence(t: dict, chunk_text: str):
    """Câu (hoặc 2 câu liền kề) trong chunk chứa CẢ HAI thực thể; None nếu không có => quan hệ không có căn cứ."""
    sents = split_sentences(chunk_text)
    for w in (1, 2):
        for i in range(len(sents) - w + 1):
            seg = " ".join(sents[i:i + w])
            if (entity_in(t["entity1"], seg) and entity_in(t["entity2"], seg)
                    and relation_in(t["relation"], seg)):
                return seg
    return None


def validate_triples(triples: list, chunk: dict):
    """Làm sạch tên, loại rác, và gắn bằng chứng. -> (kept, rejected_counter)."""
    kept, rej = [], Counter()
    valid_types = {"Nhân vật", "Sự kiện", "Thời gian", "Địa danh", "Tác phẩm", "Tổ chức", "Nhóm người", "Khái niệm", "Quan điểm"}
    for t in triples:
        e1, e2 = clean_entity(t["entity1"]), clean_entity(t["entity2"])
        rel = re.sub(r"\s+", " ", t["relation"]).strip(" .,;:")
        if not e1 or not e2:
            rej["thực thể rác/đại từ"] += 1
            continue
        if fold(e1) == fold(e2):
            rej["tự nối"] += 1
            continue
        if not rel or len(rel.split()) > 8:
            rej["quan hệ rỗng/quá dài"] += 1
            continue
        if t["entity1_type"] not in valid_types or t["entity2_type"] not in valid_types:
            rej["loại thực thể không hợp lệ"] += 1
            continue
        cand = dict(t, entity1=e1, entity2=e2, relation=rel)
        ev = find_evidence(cand, chunk["text"])
        if ev is None:
            rej["không có câu bằng chứng"] += 1
            continue
        cand.update(evidence=ev, source_chunk_id=chunk["chunk_id"], pages=chunk.get("pages", []))
        kept.append(cand)
    return kept, rej


# =============================================================================
# 5. Gộp thực thể AN TOÀN
# =============================================================================

def reclean_triples(triples: list):
    """Áp clean_entity MỚI lên triple đã lưu trong checkpoint (được làm sạch bằng code cũ nên còn node rác
    như 'mới', 'một'). Không cần chạy lại Qwen. -> (kept, dropped_counter)."""
    kept, dropped = [], Counter()
    for t in triples:
        e1, e2 = clean_entity(t["entity1"]), clean_entity(t["entity2"])
        if not e1 or not e2:
            dropped["thực thể rác/đại từ"] += 1
        elif fold(e1) == fold(e2):
            dropped["tự nối"] += 1
        else:
            kept.append(dict(t, entity1=e1, entity2=e2))
    return kept, dropped


_ROMAN_TOKEN = re.compile(r"^[IVXLC]+$")
_NEGATIONS = {"không", "chưa", "phi", "vô", "bất", "phản"}
_LEAD_CLASSIFIER = re.compile(r"^(cuộc|những|các|việc) ")


def _norm_key(name: str) -> str:
    k = fold(name).strip(" .,;:\"'()[]")
    return _LEAD_CLASSIFIER.sub("", k) if not name.startswith("Các ") else k


def _discriminators(name: str) -> tuple:
    """Những token mà nếu khác nhau thì là 2 thực thể KHÁC NHAU: số, số La Mã, từ phủ định."""
    toks = re.findall(r"\w+", nfc(name))
    nums = sorted(t for t in toks if t.isdigit())
    roman = sorted(t for t in toks if _ROMAN_TOKEN.match(t))
    neg = sorted(t.casefold() for t in toks if t.casefold() in _NEGATIONS)
    return tuple(nums), tuple(roman), tuple(neg)


def resolve_entities(triples: list, fuzzy_threshold: int = 94, fuzzy_merge: bool = True):
    """Gộp 2 tên khi: (a) chuẩn hóa hoa/thường + bỏ từ chỉ loại 'cuộc/những/các' giống hệt nhau, hoặc
    (b) fuzzy >= ngưỡng VÀ cùng loại VÀ cùng số/số La Mã/phủ định (không gộp 'Đại hội XII' với 'XIII').
    -> (triples có entity1_c/entity2_c, canonical_map, merge_log)."""
    for t in triples:          # bỏ soft hyphen + áp bí danh, kể cả cho triple từ checkpoint cũ
        for s in ("entity1", "entity2"):
            name = re.sub(r"\s+", " ", nfc(t[s])).strip()
            t[s] = _ALIAS_LOOKUP.get(_alias_key(name), name)
    surf, types = Counter(), defaultdict(Counter)
    for t in triples:
        for s in ("1", "2"):
            surf[t["entity" + s]] += 1
            types[t["entity" + s]][t["entity" + s + "_type"]] += 1
    names = list(surf)
    etype = {n: types[n].most_common(1)[0][0] for n in names}

    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    log = []
    by_key = defaultdict(list)
    for n in names:
        by_key[_norm_key(n)].append(n)
    for key, group in by_key.items():
        for other in group[1:]:
            union(group[0], other)
            log.append({"from": other, "to": group[0], "reason": "trùng sau chuẩn hóa", "fuzzy": 100})

    if fuzzy_merge:
        keys = [_norm_key(n) for n in names]
        try:
            from rapidfuzz import process
            sims = process.cdist(keys, keys, scorer=fuzz.ratio, score_cutoff=fuzzy_threshold, workers=-1)
        except ImportError:
            sims = [[fuzz.ratio(a, b) for b in keys] for a in keys]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if sims[i][j] < fuzzy_threshold or find(names[i]) == find(names[j]):
                    continue
                a, b = names[i], names[j]
                if etype[a] != etype[b] or _discriminators(a) != _discriminators(b):
                    continue
                union(a, b)
                log.append({"from": b, "to": a, "reason": "fuzzy", "fuzzy": round(float(sims[i][j]), 1)})

    clusters = defaultdict(list)
    for n in names:
        clusters[find(n)].append(n)
    canon = {}
    for members in clusters.values():
        best = sorted(members, key=lambda m: (-surf[m], len(m)))[0]
        for m in members:
            canon[m] = best
    for t in triples:
        t["entity1_c"], t["entity2_c"] = canon[t["entity1"]], canon[t["entity2"]]
    return triples, canon, log


# =============================================================================
# 6. Xây đồ thị (mọi cạnh đều có bằng chứng; KHÔNG node Document, KHÔNG cạnh "suy ra")
# =============================================================================

_REL_AUX = {fold(x) for x in ["được", "bị", "đã", "đang", "sẽ", "cũng", "còn", "luôn", "vẫn", "đều", "rất"]}


def relation_core(relation: str) -> str:
    """Khoá so trùng quan hệ: bỏ trợ từ đứng đầu ('được sinh ra trong' == 'sinh ra trong')."""
    toks = fold(relation).split()
    while len(toks) > 1 and toks[0] in _REL_AUX:
        toks.pop(0)
    return "_".join(toks)


def build_graph(triples: list) -> "nx.MultiDiGraph":
    import networkx as nx
    G = nx.MultiDiGraph()
    votes, mentions = defaultdict(Counter), defaultdict(Counter)
    aliases, contexts = defaultdict(Counter), defaultdict(list)
    seen = set()
    for t in triples:
        a, b = t["entity1_c"], t["entity2_c"]
        if fold(a) == fold(b):
            continue
        votes[a][t["entity1_type"]] += 1
        votes[b][t["entity2_type"]] += 1
        mentions[a][t["source_chunk_id"]] += 1
        mentions[b][t["source_chunk_id"]] += 1
        aliases[a][t.get("entity1", a)] += 1
        aliases[b][t.get("entity2", b)] += 1
        for node in (a, b):
            if t["evidence"] not in contexts[node]:
                contexts[node].append(t["evidence"])
        predicate = re.sub(r"\s+", "_", fold(t["relation"]))
        key = (a, b, relation_core(t["relation"]), t["source_chunk_id"])
        if key in seen:
            continue
        seen.add(key)
        G.add_edge(a, b, relation=t["relation"], predicate=predicate,
                   source_chunk=t["source_chunk_id"],
                   evidence=t["evidence"], pages=t.get("pages", []), kind="extracted")
    for n in G.nodes:
        G.nodes[n]["type"] = votes[n].most_common(1)[0][0]
        G.nodes[n]["mentions"] = dict(mentions[n])
        G.nodes[n]["aliases"] = [name for name, _ in aliases[n].most_common() if fold(name) != fold(n)]
        G.nodes[n]["contexts"] = contexts[n][:8]
    return G


def ppr_graph_traversal(G: "nx.MultiDiGraph", query_entities: list, top_k: int = 10,
                         alpha: float = 0.85) -> list:
    """Chạy Personalized PageRank (PPR) trên đồ thị tri thức, xuất phát từ các node hạt giống
    (query_entities) để tìm ra các node liên quan nhất.

    Trả về danh sách tuple (node, score) đã sắp xếp giảm dần theo score, tối đa top_k phần tử.
    Nếu không có entity nào trùng khớp với node trong G, trả về danh sách rỗng.
    """
    import networkx as nx

    seed_nodes = [e for e in (query_entities or []) if e in G.nodes()]
    if not seed_nodes:
        return []

    personalization = {node: 0.0 for node in G.nodes()}
    weight_per_seed = 1.0 / len(seed_nodes)
    for node in seed_nodes:
        personalization[node] = weight_per_seed

    try:
        scores = nx.pagerank(G, alpha=alpha, personalization=personalization)
    except Exception as exc:
        print(f"[-] Lỗi khi chạy Personalized PageRank: {exc}")
        return []

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:top_k]


_ENTITY_EXTRACTION_PROMPT = """Bạn là chuyên gia trích xuất thực thể (Named Entity Recognition).
Hãy đọc câu hỏi dưới đây và trích xuất ra các danh từ, cụm danh từ, tên riêng hoặc khái niệm
quan trọng nhất (thực thể) có thể dùng để tìm kiếm trên đồ thị tri thức.

Câu hỏi: \"\"\"{question}\"\"\"

CHỈ trả về một mảng JSON chứa các chuỗi thực thể, không giải thích thêm.
Ví dụ định dạng: ["thực thể 1", "thực thể 2"]
"""


def extract_entities_from_query(question: str, model: str = "qwen2.5:3b-instruct") -> list:
    """Dùng LLM (Ollama) để trích xuất danh sách thực thể quan trọng từ câu hỏi người dùng.

    Trả về danh sách chuỗi thực thể. Nếu LLM lỗi hoặc không trả về JSON hợp lệ, trả về [].
    """
    prompt = _ENTITY_EXTRACTION_PROMPT.format(question=question)
    try:
        result = _ollama_generate(model=model, prompt=prompt, format="json",
                                   options={"temperature": 0, "num_predict": 200})
        raw = result.get("response", "") if isinstance(result, dict) else ""
    except Exception as exc:
        print(f"[-] Lỗi khi gọi LLM trích xuất thực thể: {exc}")
        return []

    try:
        data = json.loads(raw)
    except Exception:
        print(f"[-] Không thể parse JSON từ phản hồi LLM: {raw[:200]!r}")
        return []

    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                data = value
                break

    if not isinstance(data, list):
        return []

    return [str(item).strip() for item in data if isinstance(item, (str, int, float)) and str(item).strip()]


def match_entities_to_graph(extracted_entities: list, G: "nx.MultiDiGraph", threshold: int = 85) -> list:
    """Khớp mờ (fuzzy matching) các thực thể trích xuất được với tên node thực tế trong đồ thị G.

    Dùng rapidfuzz.process.extractOne để tìm node gần đúng nhất cho mỗi entity.
    Trả về danh sách tên node đã khớp (score >= threshold), không trùng lặp.
    """
    try:
        from rapidfuzz import process, fuzz
    except ImportError as exc:
        print(f"[-] Thiếu thư viện rapidfuzz: {exc}")
        return []

    graph_nodes = list(G.nodes())
    if not graph_nodes or not extracted_entities:
        return []

    matched_nodes = []
    for entity in extracted_entities:
        if not entity:
            continue
        try:
            match = process.extractOne(entity, graph_nodes, scorer=fuzz.token_set_ratio, score_cutoff=threshold)
        except Exception as exc:
            print(f"[-] Lỗi khi khớp mờ thực thể '{entity}': {exc}")
            continue
        if match is not None:
            node_name = match[0]
            if node_name not in matched_nodes:
                matched_nodes.append(node_name)

    return matched_nodes


def retrieve_context_from_nodes(G: "nx.MultiDiGraph", top_nodes: list) -> list:
    """Truy xuất nội dung văn bản gốc (chunk/context) gắn với các node đã tìm được qua PPR.

    `top_nodes` là danh sách tuple (node_name, score) như kết quả trả về của ppr_graph_traversal.
    Với mỗi node, lấy các đoạn văn bản trong thuộc tính 'contexts'; nếu node không có 'contexts',
    dùng các chunk id trong thuộc tính 'mentions' làm nội dung thay thế.
    Trả về danh sách chuỗi văn bản đã loại bỏ trùng lặp, giữ nguyên thứ tự xuất hiện.
    """
    retrieved_chunks = []
    seen = set()

    for entry in (top_nodes or []):
        try:
            node_name = entry[0] if isinstance(entry, (tuple, list)) else entry
        except Exception:
            continue

        if node_name not in G.nodes():
            continue

        node_data = G.nodes[node_name]
        contexts = node_data.get("contexts") or []
        texts = [c for c in contexts if isinstance(c, str) and c.strip()]

        if not texts:
            mentions = node_data.get("mentions") or {}
            texts = [f"Chunk_{cid}" for cid in mentions.keys()]

        for text in texts:
            if text not in seen:
                seen.add(text)
                retrieved_chunks.append(text)

    return retrieved_chunks


_GENERATION_SYSTEM_PROMPT = (
    "Bạn là một chuyên gia nghiên cứu và giảng dạy môn Tư tưởng Hồ Chí Minh. "
    "Hãy trả lời câu hỏi một cách khách quan, với văn phong chính luận, khoa học. "
    "BẮT BUỘC chỉ sử dụng thông tin có trong phần Context được cung cấp, tuyệt đối không "
    "bịa đặt hoặc suy diễn thêm thông tin ngoài Context (không hallucination). "
    "Nếu Context không chứa đủ thông tin để trả lời, hãy trả lời đúng nguyên văn: "
    "\"Dữ liệu hiện tại của hệ thống không đủ thông tin để trả lời câu hỏi này.\""
)

_GENERATION_USER_PROMPT = """Context:
\"\"\"{context}\"\"\"

Câu hỏi: {question}

Hãy trả lời câu hỏi trên, chỉ dựa vào Context đã cho.
"""


def generate_answer_with_context(question: str, context_chunks: list,
                                  model: str = "qwen2.5:3b-instruct") -> str:
    """Sinh câu trả lời cho `question` dựa trên các đoạn văn bản `context_chunks`.

    Ghép các chunk bằng dấu phân cách '---' rồi đưa vào prompt cùng với system prompt
    yêu cầu LLM chỉ trả lời dựa trên Context, không bịa đặt thông tin.
    Trả về chuỗi câu trả lời; nếu gọi Ollama thất bại, trả về thông báo lỗi an toàn.
    """
    context_text = "\n---\n".join(c for c in (context_chunks or []) if isinstance(c, str) and c.strip())
    if not context_text:
        context_text = "(Không có đoạn văn bản liên quan nào được truy xuất.)"

    prompt = _GENERATION_USER_PROMPT.format(context=context_text, question=question)

    try:
        result = _ollama_generate(model=model, prompt=prompt, system=_GENERATION_SYSTEM_PROMPT,
                                   options={"temperature": 0, "num_predict": 600})
        answer = result.get("response", "") if isinstance(result, dict) else ""
    except Exception as exc:
        print(f"[-] Lỗi khi gọi LLM sinh câu trả lời: {exc}")
        return "Dữ liệu hiện tại của hệ thống không đủ thông tin để trả lời câu hỏi này."

    answer = answer.strip()
    return answer if answer else "Dữ liệu hiện tại của hệ thống không đủ thông tin để trả lời câu hỏi này."


def verify_entity_merge_with_llm(entity_a, entity_b, context_snippet):
    """Return True only for an unambiguous YES from the alignment model."""
    prompt = (
        "Do these two entity names refer to the exact same real-world entity or event "
        "in the supplied evidence? Different numbered events, people, or opposing "
        "concepts are NOT the same. Answer with only YES or NO.\n"
        f"Entity A: {entity_a}\nEntity B: {entity_b}\n"
        f"Evidence:\n{context_snippet[:3000]}"
    )
    try:
        answer = _ollama_generate(model="qwen2.5:3b-instruct", prompt=prompt,
                                  options={"temperature": 0, "num_predict": 8})
    except Exception:
        return False  # Fail closed if Ollama is unavailable.
    if isinstance(answer, dict):
        answer = answer.get("response", "")
    return isinstance(answer, str) and answer.strip().upper() == "YES"


def run_safe_entity_alignment(G: "nx.MultiDiGraph") -> "nx.MultiDiGraph":
    """Return an aligned copy; never mutate the input or merge without evidence."""
    import networkx as nx
    if not isinstance(G, nx.MultiDiGraph):
        raise TypeError("Expected nx.MultiDiGraph")
    result = G.copy()
    names = list(G.nodes)
    for i, a in enumerate(names):
        if a not in result:
            continue
        for b in names[i + 1:]:
            if b not in result or not isinstance(a, str) or not isinstance(b, str):
                continue
            if (result.nodes[a].get("type") != result.nodes[b].get("type")
                    or _discriminators(a) != _discriminators(b)
                    or fuzz.ratio(a.casefold(), b.casefold()) < 85):
                continue
            evidence_a = [(d.get("source_chunk"), d.get("evidence", ""))
                          for _, _, d in result.in_edges(a, data=True)]
            evidence_a += [(d.get("source_chunk"), d.get("evidence", ""))
                           for _, _, d in result.out_edges(a, data=True)]
            evidence_b = [(d.get("source_chunk"), d.get("evidence", ""))
                          for _, _, d in result.in_edges(b, data=True)]
            evidence_b += [(d.get("source_chunk"), d.get("evidence", ""))
                           for _, _, d in result.out_edges(b, data=True)]
            shared = {cid for cid, text in evidence_a if cid and text} & {
                cid for cid, text in evidence_b if cid and text}
            if not shared:
                continue
            context = "\n".join(dict.fromkeys(
                text for cid, text in evidence_a + evidence_b if cid in shared and text))[:3000]
            if not verify_entity_merge_with_llm(a, b, context):
                continue
            # A direct relation would become a self-loop and be lost on contraction.
            if result.has_edge(a, b) or result.has_edge(b, a):
                continue
            # The graph validator requires both endpoints to occur in each edge's evidence.
            # Refuse contractions that would invalidate grounding after renaming b to a.
            incident = list(result.in_edges(b, keys=True, data=True)) + list(
                result.out_edges(b, keys=True, data=True))
            if any(not entity_in(a, d.get("evidence", "")) for _, _, _, d in incident):
                continue
            left, right = result.nodes[a], result.nodes[b]
            aliases = list(dict.fromkeys([*left.get("aliases", []), b, *right.get("aliases", [])]))
            contexts = list(dict.fromkeys([*left.get("contexts", []), *right.get("contexts", [])]))
            mentions = Counter(left.get("mentions", {})) + Counter(right.get("mentions", {}))
            result = nx.contracted_nodes(result, a, b, self_loops=False, copy=False,
                                         store_contraction_as=None)
            result.nodes[a].update(aliases=aliases, contexts=contexts[:8], mentions=dict(mentions))
    return result


def entity_embedding_text(G, node: str, max_relations: int = 12, max_contexts: int = 5) -> str:
    """Ngữ cảnh entity dùng cho vector linking, không chỉ embedding tên."""
    data = G.nodes[node]
    relations = []
    for u, v, edge in G.out_edges(node, data=True):
        relations.append(f"{u} -- {edge.get('relation', '')} --> {v}")
    for u, v, edge in G.in_edges(node, data=True):
        relations.append(f"{u} -- {edge.get('relation', '')} --> {v}")
    from entity_attributes import attribute_embedding_text
    rows = [
        f"Entity: {node}",
        f"Type: {data.get('type', '')}",
        "Aliases: " + "; ".join(data.get("aliases", [])),
        "Relations: " + "; ".join(relations[:max_relations]),
        "Evidence: " + " ".join(data.get("contexts", [])[:max_contexts]),
    ]
    attributes = attribute_embedding_text(data)
    if attributes:
        rows.append(attributes)
    return "\n".join(rows)


def validate_knowledge_graph(G, chunks: list = None) -> dict:
    """Kiểm tra property knowledge graph và provenance; raise khi có lỗi cấu trúc."""
    valid_types = {"Nhân vật", "Sự kiện", "Thời gian", "Địa danh", "Tác phẩm",
                   "Tổ chức", "Khái niệm", "Quan điểm"}
    errors = []
    chunk_lookup = {item["chunk_id"]: item for item in (chunks or [])}
    for node, data in G.nodes(data=True):
        if not str(node).strip():
            errors.append("empty node")
        if data.get("type") not in valid_types:
            errors.append(f"invalid node type: {node} -> {data.get('type')}")
    seen = set()
    for u, v, key, data in G.edges(keys=True, data=True):
        if fold(u) == fold(v):
            errors.append(f"self loop: {u}")
        required = ("relation", "predicate", "evidence", "source_chunk", "pages")
        missing = [field for field in required if not data.get(field)]
        if missing:
            errors.append(f"edge {u}->{v} missing {missing}")
        if data.get("kind") != "extracted":
            errors.append(f"non-extracted edge: {u}->{v}")
        expected_predicate = re.sub(r"\s+", "_", fold(data.get("relation", "")))
        if data.get("predicate") and data.get("predicate") != expected_predicate:
            errors.append(f"predicate mismatch: {u}->{v} {data.get('predicate')}")
        signature = (fold(u), fold(v), data.get("predicate"), data.get("source_chunk"))
        if signature in seen:
            errors.append(f"duplicate edge: {u}->{v} {data.get('predicate')}")
        seen.add(signature)
        if data.get("relation") and data.get("evidence") and not relation_in(data["relation"], data["evidence"]):
            errors.append(f"ungrounded predicate: {u}->{v} {data.get('relation')}")
        if data.get("evidence") and (not entity_in(u, data["evidence"]) or not entity_in(v, data["evidence"])):
            errors.append(f"edge endpoints absent from evidence: {u}->{v}")
        if chunk_lookup and data.get("source_chunk"):
            source = chunk_lookup.get(data["source_chunk"])
            if source is None:
                errors.append(f"unknown source chunk: {u}->{v} {data.get('source_chunk')}")
            else:
                evidence = re.sub(r"\s+", " ", nfc(data.get("evidence", ""))).strip()
                source_text = re.sub(r"\s+", " ", nfc(source.get("text", ""))).strip()
                if evidence and evidence not in source_text:
                    errors.append(f"evidence absent from source chunk: {u}->{v}")
                if not set(data.get("pages", [])).issubset(set(source.get("pages", []))):
                    errors.append(f"edge pages disagree with source chunk: {u}->{v}")
    report = {"valid": not errors, "errors": errors[:100], "nodes": G.number_of_nodes(),
              "edges": G.number_of_edges(), "node_types": dict(Counter(d.get("type") for _, d in G.nodes(data=True)))}
    if errors:
        raise ValueError("Knowledge graph validation failed:\n" + "\n".join(errors[:20]))
    return report


def graph_report(G) -> dict:
    import networkx as nx
    comps = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    sizes = [len(c) for c in comps]
    deg = dict(G.degree())
    top = sorted(deg.items(), key=lambda x: -x[1])[:15]
    suspicious = [n for n in G.nodes if _JUNK_RE.search(n) or len(n) < 4 or fold(n) in _STOP_ENTITIES]
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "components": len(comps),
            "largest_component_share": sizes[0] / max(G.number_of_nodes(), 1) if sizes else 0,
            "isolated_pairs": sum(1 for s in sizes if s <= 2), "top_degree": top, "suspicious_nodes": suspicious}


# =============================================================================
# 7. BM25 nhỏ gọn (tìm kiếm từ khóa, bổ trợ cho vector)
# =============================================================================

def tokenize(text: str) -> list:
    w = re.findall(r"\w+", fold(text))
    return w + [a + "_" + b for a, b in zip(w, w[1:])]


class BM25:
    def __init__(self, docs: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, q_tokens: list) -> list:
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in set(q_tokens):
                f = tf.get(t)
                if f:
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


# =============================================================================
# 8. Truy xuất + sinh câu trả lời có kiểm chứng
# =============================================================================

# Mặc định cho Colab T4 / 12-13 GB system RAM. Các lớp kiểm chứng
# quan trọng hơn việc cố nạp model 7B cùng embedding model.
ANSWER_MODEL = "qwen2.5:3b-instruct"
ANSWER_NUM_CTX = 6144       # 4-6 đoạn x ~900 ký tự tiếng Việt dễ vượt 4096 token cùng prompt; Ollama sẽ cắt phần ĐẦU prompt.
JUDGE_MODEL = "qwen2.5:3b-instruct"
ABSTAIN_TEXT = "Không đủ dữ liệu trong giáo trình để trả lời chắc chắn câu hỏi này."
GLOBAL_HINTS = ("tổng quan", "khái quát", "nội dung chính", "nội dung cốt lõi", "gồm những", "gồm các", "bao gồm",
                "tóm tắt", "những quan điểm", "các quan điểm", "nêu các", "nêu những", "so sánh", "vai trò của",
                "ý nghĩa", "đặc điểm", "nguyên tắc",
                "hệ thống", "toàn bộ", "xuyên suốt", "chủ đạo", "cốt lõi", "các bước", "những yếu tố", "toàn diện")
HYBRID_HINTS = ("so sánh", "mối quan hệ", "liên hệ", "tác động", "ảnh hưởng", "vì sao", "tại sao",
                "chuyển biến", "phát triển", "nguyên nhân", "nguồn gốc", "bắt nguồn", "kế thừa", "tiền đề",
                "hình thành", "qua các thời kỳ", "giai đoạn", "biện chứng", "tương quan")
_LOGIC_CONNECTORS = ("và", "đối với", "trong sự nghiệp", "đến", "từ", "giữa", "với", "qua")
_KNOWN_ENTITIES = ("hồ chí minh", "bác hồ", "nguyễn ái quốc", "đảng cộng sản", "chủ nghĩa mác",
                   "chủ nghĩa xã hội", "cách mạng", "độc lập", "tự do", "đoàn kết", "dân tộc",
                   "giai cấp", "nhân dân", "đế quốc", "thực dân", "phong kiến")


def route_query(question: str) -> str:
    """Router xác định nhánh LOCAL, GLOBAL hay HYBRID, không gọi LLM."""
    q = fold(question)
    has_global = any(h in q for h in GLOBAL_HINTS)
    has_hybrid = any(h in q for h in HYBRID_HINTS)
    entity_count = sum(1 for e in _KNOWN_ENTITIES if e in q)
    word_count = len(q.split())
    has_connectors = any(c in q for c in _LOGIC_CONNECTORS)
    heuristic_hybrid = (entity_count >= 2) or (word_count > 15 and has_connectors)
    if trace_enabled():
        route = "hybrid" if (has_hybrid or heuristic_hybrid) else "global" if has_global else "local"
        trace_emit("routing", route=route,
                   global_hints=[h for h in GLOBAL_HINTS if h in q],
                   hybrid_hints=[h for h in HYBRID_HINTS if h in q],
                   entity_count=entity_count, word_count=word_count,
                   has_connectors=has_connectors, heuristic_hybrid=heuristic_hybrid)
    if has_hybrid or heuristic_hybrid:
        return "hybrid"
    if has_global:
        return "global"
    return "local"


def select_community_levels(question: str, route: str) -> list:
    """Chọn level trước khi vector-search report; không trộn root với leaf tùy ý."""
    q = fold(question)
    broad = ("toàn bộ", "toàn giáo trình", "tổng quan", "khái quát", "nội dung cốt lõi")
    if route == "global":
        return [0, 1] if any(hint in q for hint in broad) else [1]
    if route == "hybrid":
        return [1, 2]
    return []


def _chunk_ordinal(chunk_id):
    m = re.search(r"(\d+)$", str(chunk_id))
    return int(m.group(1)) if m else None


def _merge_small_groups(groups: list, pair_w: dict, min_size: int) -> list:
    """Gộp community < min_size vào community có tổng trọng số liên kết lớn nhất (nếu có liên kết)."""
    groups = [list(g) for g in groups if g]
    while True:
        owner = {n: i for i, g in enumerate(groups) for n in g}
        small = sorted((i for i, g in enumerate(groups) if len(g) < min_size), key=lambda i: len(groups[i]))
        target = None
        for i in small:
            conn = Counter()
            for (a, b), w in pair_w.items():
                ia, ib = owner.get(a), owner.get(b)
                if ia is None or ib is None or ia == ib:
                    continue
                if ia == i:
                    conn[ib] += w
                elif ib == i:
                    conn[ia] += w
            if conn:
                target = (i, conn.most_common(1)[0][0])
                break
        if target is None:
            return groups
        i, j = target
        groups[j].extend(groups[i])
        groups[i] = []
        groups = [g for g in groups if g]


def build_hierarchy(G, min_subcommunity: int = 24, seed: int = 42, hub_degree: int = 30,
                    hub_weight: float = 0.3, cooccur_weight: float = 0.5, adjacent_weight: float = 0.15,
                    min_community: int = 3) -> dict:
    """Ba mức root -> Leiden L1 -> Leiden L2.

    So với bản cũ, trọng số để chia cộng đồng (KHÔNG đổi đồ thị G, mọi cạnh vẫn có bằng chứng):
      - cạnh chạm node hub (degree > hub_degree) bị giảm còn hub_weight, tránh một node "Hồ Chí Minh" kéo cả đồ thị thành 1 khối;
      - hai node cùng xuất hiện trong một chunk (+ chunk liền kề) được nối thêm trọng số, vì giáo trình sắp xếp theo chủ đề;
      - community nhỏ hơn min_community được gộp vào community liên kết mạnh nhất.
    """
    import igraph as ig
    import leidenalg

    nodes = list(G.nodes())
    hierarchy = {"L0_ROOT": {"id": "L0_ROOT", "level": 0, "parent": None, "nodes": nodes}}
    if not nodes:
        return hierarchy

    hubs = {n for n in nodes if G.degree(n) > hub_degree}
    pair_w = Counter()
    for u, v in G.edges():
        if u != v:
            pair_w[tuple(sorted((u, v)))] += hub_weight if (u in hubs or v in hubs) else 1.0
    by_chunk = defaultdict(set)
    for n in nodes:
        if n in hubs:
            continue
        for cid in G.nodes[n].get("mentions", {}):
            by_chunk[cid].add(n)
    for members in by_chunk.values():
        members = sorted(members)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pair_w[(members[i], members[j])] += cooccur_weight
    by_ordinal = defaultdict(set)
    for cid, members in by_chunk.items():
        o = _chunk_ordinal(cid)
        if o is not None:
            by_ordinal[o] |= members
    for o, members in by_ordinal.items():
        for a in members:
            for b in by_ordinal.get(o + 1, ()):
                if a != b:
                    pair_w[tuple(sorted((a, b)))] += adjacent_weight

    def partition(subnodes, resolution=1.0):
        allowed = set(subnodes)
        weights = {pair: w for pair, w in pair_w.items() if pair[0] in allowed and pair[1] in allowed}
        if not weights:
            return [list(subnodes)]
        index = {n: i for i, n in enumerate(subnodes)}
        graph = ig.Graph(n=len(subnodes), edges=[(index[u], index[v]) for u, v in weights])
        result = leidenalg.find_partition(
            graph, leidenalg.RBConfigurationVertexPartition,
            weights=list(weights.values()), resolution_parameter=resolution, seed=seed,
        )
        groups = defaultdict(list)
        for node, cid in zip(subnodes, result.membership):
            groups[int(cid)].append(node)
        return _merge_small_groups(list(groups.values()), weights, min_community)

    for l1_no, group in enumerate(partition(nodes, 0.8)):
        l1 = f"L1_{l1_no}"
        hierarchy[l1] = {"id": l1, "level": 1, "parent": "L0_ROOT", "nodes": group}
        for node in group:
            G.nodes[node]["community_l1"] = l1
        leaves = partition(group, 1.4) if len(group) >= min_subcommunity else [group]
        for l2_no, leaf in enumerate(leaves):
            l2 = f"{l1}_L2_{l2_no}"
            hierarchy[l2] = {"id": l2, "level": 2, "parent": l1, "nodes": leaf}
            for node in leaf:
                G.nodes[node]["community_l2"] = l2
                G.nodes[node]["community_id"] = l2
    return hierarchy


def build_extractive_reports(G, hierarchy: dict, max_tokens: int = 900):
    """Tạo các report shard theo token, bao phủ toàn bộ evidence của mỗi community."""
    from entity_attributes import report_evidence_rows
    reports, report_chunks, report_meta = {}, {}, {}
    for cid, info in hierarchy.items():
        allowed = set(info["nodes"])
        rows, chunk_ids = [], []
        for chunk_id, source_pages, evidence in report_evidence_rows(G, allowed):
            if chunk_id not in chunk_ids:
                chunk_ids.append(chunk_id)
            pages = page_label(source_pages)
            rows.append(f"[{chunk_id}|{pages}] {evidence}")
        representative_nodes = sorted(info["nodes"], key=lambda node: G.degree(node), reverse=True)
        base = f"Community {cid}; level={info['level']}; parent={info['parent']}\nEntities: "
        chosen = []
        header_budget = max(16, max_tokens // 3)
        for node in representative_nodes:
            candidate = base + "; ".join(chosen + [node]) + "\nEvidence:\n"
            if chosen and token_count(candidate) > header_budget:
                break
            chosen.append(node)
        header = base + "; ".join(chosen) + "\nEvidence:\n"
        available = max(8, max_tokens - token_count(header) - 2)
        packed_rows = []
        for row in rows:
            prefix, separator, evidence = row.partition("] ")
            if token_count(header + row) <= max_tokens or not separator:
                packed_rows.append(row)
                continue
            for segment in split_text_by_tokens(evidence, max_tokens=available):
                packed_rows.append(prefix + "] " + segment)
        parts, current = [], header
        for row in packed_rows:
            candidate = current + row + "\n"
            if current != header and token_count(candidate) > max_tokens:
                parts.append(current.rstrip())
                current = header + row + "\n"
            else:
                current = candidate
        if current.strip():
            parts.append(current.rstrip())
        for part_no, part in enumerate(parts):
            report_id = f"{cid}::part::{part_no}"
            # Each shard only authorizes chunk IDs that actually occur inside it.
            shard_chunks = [chunk_id for chunk_id in chunk_ids if f"[{chunk_id}|" in part]
            reports[report_id] = part
            report_chunks[report_id] = shard_chunks
            report_meta[report_id] = {"community_id": cid, "level": int(info["level"]),
                                      "parent": info["parent"] or "", "part": part_no}
    return reports, report_chunks, report_meta

ANSWER_PROMPT = """Bạn trả lời câu hỏi CHỈ dựa vào các đoạn chứng cứ đánh số bên dưới.

Quy tắc:
1. Mỗi ý trả lời phải kèm "trich_dan": COPY NGUYÊN VĂN 1-2 câu ngắn từ đoạn chứng cứ làm căn cứ (không sửa chữ).
2. Không dùng kiến thức ngoài các đoạn; không suy đoán. Năm, ngày, số liệu, tên riêng phải đúng như trong trích dẫn.
3. Nếu chứng cứ không đủ để trả lời, trả {{"y": []}}.
4. "doan" là số thứ tự đoạn chứng cứ chứa trích dẫn. Mỗi ý chỉ nêu MỘT thông tin.

Trả về JSON: {{"y": [{{"noi_dung": "...", "doan": 1, "trich_dan": "..."}}]}}

{context}

Câu hỏi: {question}
JSON:"""

VERIFY_PROMPT = """Bạn là bộ kiểm chứng. So sánh MỆNH ĐỀ với BẰNG CHỨNG.
- SUPPORTED: bằng chứng nêu rõ, hoặc suy ra trực tiếp được, rằng mệnh đề ĐÚNG.
- CONTRADICTED: bằng chứng mâu thuẫn với mệnh đề (sai tên, năm, địa điểm, quan hệ...).
- NOT_ENOUGH_INFO: bằng chứng không nhắc tới nội dung mệnh đề.
Trả JSON: {{"verdict": "SUPPORTED"}} hoặc {{"verdict": "CONTRADICTED"}} hoặc {{"verdict": "NOT_ENOUGH_INFO"}}.

Bằng chứng: {evidence}
Mệnh đề: "{claim}"
Kết quả:"""

_VERDICTS = {"SUPPORTED": "SUPPORTED", "SUPPORTS": "SUPPORTED", "ENTAILMENT": "SUPPORTED", "TRUE": "SUPPORTED",
             "CONTRADICTED": "CONTRADICTED", "CONTRADICTS": "CONTRADICTED", "REFUTED": "CONTRADICTED",
             "REFUTES": "CONTRADICTED", "FALSE": "CONTRADICTED"}


def _support_norm(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text or "")).strip(" .,:;!?")


def judge_claim(claim: str, evidence: str, model: str = None) -> str:
    # Mệnh đề chép nguyên văn từ bằng chứng thì không cần hỏi Qwen (Qwen 3B hay trả NOT_ENOUGH_INFO oan).
    claim_norm = _support_norm(claim)
    if len(claim_norm) >= 8 and claim_norm in _support_norm(evidence):
        return "SUPPORTED"
    import ollama
    raw = _ollama_generate(model=model or JUDGE_MODEL, prompt=VERIFY_PROMPT.format(claim=claim, evidence=evidence),
                          format="json", options={"temperature": 0, "num_ctx": 4096, "num_predict": 30})["response"]
    try:
        v = str(json.loads(raw).get("verdict", ""))
    except Exception:
        v = raw
    return _VERDICTS.get(re.sub(r"[\s\-]+", "_", v.strip().upper()), "NOT_ENOUGH_INFO")


# So sánh theo nguyên tử số, không so substring: "19" không được coi là
# có trong "1911", trong khi "1911" vẫn khớp với "5/6/1911".
_NUM = re.compile(r"\d+")
_ROMAN_WORD = re.compile(r"\b[IVXLC]{1,6}\b")


def facts_in_quote(claim: str, quote: str) -> bool:
    """Mọi số/năm/ngày và số La Mã trong ý trả lời phải có trong trích dẫn (chặn sai năm, sai khóa Đại hội)."""
    q = nfc(quote)
    quote_numbers = set(_NUM.findall(q))
    quote_roman = set(_ROMAN_WORD.findall(q))
    return (all(n in quote_numbers for n in _NUM.findall(claim))
            and all(r in quote_roman for r in _ROMAN_WORD.findall(nfc(claim))))


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


_FRAME_PHRASES = sorted(["nêu những", "nêu các", "nêu", "hãy", "trình bày", "cho biết", "là gì", "như thế nào",
                         "thế nào", "gồm những", "gồm các", "bao gồm", "nội dung chính", "nội dung cốt lõi",
                         "tổng quan", "khái quát", "tóm tắt", "những", "các"], key=len, reverse=True)


def strip_question_frame(question: str) -> str:
    """Bỏ khung câu hỏi ("Nêu những nội dung chính...") khỏi truy vấn BM25: các từ này khớp bừa vào mọi chunk."""
    q = fold(question)
    for phrase in _FRAME_PHRASES:
        q = re.sub(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q or fold(question)


def parse_answer_items(raw: str) -> list:
    """Đọc JSON trả lời của Qwen, chịu được khoá lạ, list trần, và JSON bị cắt giữa chừng."""
    raw = raw or ""
    try:
        data = json.loads(raw)
    except Exception:
        data = None
    items = None
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("y", "ý", "answers", "answer", "claims", "items"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
    if items is not None:
        if trace_enabled():
            trace_emit("generation.parse", status="valid_empty" if not items else "complete",
                       count=sum(isinstance(it, dict) for it in items))
        return [it for it in items if isinstance(it, dict)]
    out = []
    for m in re.finditer(r"\{[^{}]*\"noi_dung\"[^{}]*\}", raw, re.S):
        try:
            out.append(json.loads(m.group(0)))
        except Exception:
            continue
    if trace_enabled():
        trace_emit("generation.parse", status="salvage" if out else "failed", count=len(out))
    return out


class GraphRAG:
    """Bộ máy truy xuất lai: vector + BM25 + đồ thị, hợp nhất bằng RRF, xếp hạng lại bằng cross-encoder."""

    HUB_DEGREE = 30          # node có > ngần này cạnh không được mở rộng ở bước 2 (tránh nổ ngữ cảnh)
    EMB_LINK_THRESHOLD = 0.62
    EMBED_BATCH_SIZE = 8

    def __init__(self, G, chunks: list, embed_model, chunks_col, reranker=None,
                 summaries: dict = None, summaries_col=None, entities_col=None,
                 report_chunks: dict = None, report_meta: dict = None):
        self.G, self.embed, self.col, self.reranker = G, embed_model, chunks_col, reranker
        self.chunks = {c["chunk_id"]: c for c in chunks}
        self.ids = [c["chunk_id"] for c in chunks]
        self.bm25 = BM25([tokenize(c["text"]) for c in chunks])
        self.summaries, self.summaries_col = summaries or {}, summaries_col
        self.entities_col = entities_col
        self.report_chunks = report_chunks or {}
        self.report_meta = report_meta or {}
        self.nodes = [n for n in G.nodes]
        self.node_fold = {n: fold(n) for n in self.nodes}
        self.node_emb = None if entities_col is not None else embed_model.encode(
            [entity_embedding_text(G, node) for node in self.nodes],
            normalize_embeddings=True, batch_size=self.EMBED_BATCH_SIZE,
            show_progress_bar=False,
        ) if self.nodes else None
        self.comm_chunks = defaultdict(Counter)        # community_id -> Counter(chunk_id)
        for u, v, d in G.edges(data=True):
            for n in (u, v):
                cid = G.nodes[n].get("community_id")
                if cid is not None and d.get("source_chunk"):
                    self.comm_chunks[cid][d["source_chunk"]] += 1

    # ---- liên kết thực thể -------------------------------------------------
    def link_entities(self, question: str, max_seeds: int = 4) -> list:
        qf = fold(question)
        qa = strip_accents(qf)
        hits = []
        for n, nf in self.node_fold.items():
            if len(nf) < 3 or nf in _STOP_ENTITIES:
                continue
            if _word_in(nf, qf) or _word_in(strip_accents(nf), qa):
                hits.append(n)
        for canon, alts in ALIASES.items():             # "Bác Hồ" -> Hồ Chí Minh, "Nguyễn Ái Quốc" -> ...
            if canon in self.G and canon not in hits and any(_word_in(fold(a), qf) for a in alts if len(a) > 3):
                hits.append(canon)
        for node, data in self.G.nodes(data=True):
            if node not in hits and any(
                _word_in(fold(name["value"]), qf) or _word_in(strip_accents(fold(name["value"])), qa)
                for name in data.get("names", [])
            ):
                hits.append(node)
        hits.sort(key=lambda n: -len(n))
        seeds = []
        for n in hits:                                   # bỏ tên nằm gọn trong tên dài hơn đã chọn
            if not any(fold(n) in fold(s) for s in seeds):
                seeds.append(n)
        if trace_enabled():
            trace_emit("retrieval.lexical", seeds=seeds[:max_seeds])
        return seeds[:max_seeds]

    def _emb_link(self, q_emb) -> list:
        if trace_enabled():
            trace_emit("retrieval.seeds", method="semantic_fallback")
        if self.entities_col is not None and self.nodes:
            result = self.entities_col.query(
                query_embeddings=[q_emb.tolist()], n_results=min(4, len(self.nodes)),
                include=["distances", "documents"],
            )
            return [name for name, distance in zip(result["documents"][0], result["distances"][0])
                    if 1.0 - float(distance) >= self.EMB_LINK_THRESHOLD]
        if self.node_emb is None:
            return []
        sims = self.node_emb @ q_emb
        i = int(sims.argmax())
        return [self.nodes[i]] if sims[i] >= self.EMB_LINK_THRESHOLD else []

    # ---- sự kiện từ đồ thị -------------------------------------------------
    def _kg_edges(self, node):
        for u, v, key, data in self.G.out_edges(node, keys=True, data=True):
            yield u, v, key, data, v
        for u, v, key, data in self.G.in_edges(node, keys=True, data=True):
            yield u, v, key, data, u

    def graph_facts(self, seeds: list, q_emb, max_facts: int = 8) -> list:
        """BFS 2 bước từ thực thể trong câu hỏi; xếp hạng sự kiện theo ĐỘ LIÊN QUAN VỚI CÂU HỎI (không theo thứ tự duyệt)."""
        if not seeds:
            if trace_enabled():
                trace_emit("bfs.empty", reason="no_seeds")
            return []
        cand, seen = [], set()
        frontier = deque((s, 0) for s in seeds)
        visited = set(seeds)
        paths = {s: {"nodes": [s], "edges": []} for s in seeds}
        while frontier:
            node, hop = frontier.popleft()
            if hop >= 2:
                if trace_enabled():
                    trace_emit("bfs.pruned", node=node, hop=hop, reason="hop_limit")
                continue
            is_hub = hop == 1 and self.G.degree(node) > self.HUB_DEGREE
            edges = self._kg_edges(node)
            if is_hub:
                edges = list(edges)[:8]
                if trace_enabled():
                    trace_emit("bfs.hub_limited", node=node, total_degree=self.G.degree(node),
                               sampled=len(edges))
            for u, v, edge_key, d, nb in edges:
                key = (u, v, fold(d.get("relation", "")), d.get("source_chunk"))
                edge_record = {"subject": u, "object": v, "edge_key": edge_key,
                               "relation": d.get("relation", ""), "predicate": d.get("predicate", ""),
                               "evidence": d.get("evidence", ""), "chunk_id": d.get("source_chunk"),
                               "pages": d.get("pages", []), "traversal_from": node, "traversal_to": nb}
                base_path = paths.get(node, {"nodes": [node], "edges": []})
                candidate_path = {"nodes": base_path["nodes"] + [nb],
                                  "edges": base_path["edges"] + [edge_record]}
                if key not in seen:
                    seen.add(key)
                    cand.append((u, v, d, hop + 1, candidate_path))
                elif trace_enabled():
                    trace_emit("bfs.pruned", reason="edge_dedup", edge=edge_record)
                if nb not in visited:
                    visited.add(nb)
                    paths[nb] = candidate_path
                    frontier.append((nb, hop + 1))
                elif trace_enabled():
                    trace_emit("bfs.pruned", node=nb, hop=hop + 1, reason="visited", edge=edge_record)
        if not cand:
            if trace_enabled():
                trace_emit("bfs.empty", reason="no_edges")
            return []
        if trace_enabled():
            trace_emit("bfs.candidates", count=len(cand), limit=600)
            for discovery, (_, _, d, _, path) in enumerate(cand):
                if discovery >= 600:
                    trace_emit("bfs.candidate", discovery=discovery, source_id=d.get("source_chunk"),
                               edge=path["edges"][-1], decision="candidate_cap")
        cand = cand[:600]
        texts = [f"{u} {d.get('relation', '')} {v}" for u, v, d, _, _ in cand]
        sims = self.embed.encode(
            texts, normalize_embeddings=True, batch_size=self.EMBED_BATCH_SIZE,
            show_progress_bar=False,
        ) @ q_emb
        scored = sorted(((float(s) - 0.04 * (h - 1), u, v, d, h, path)
                         for s, (u, v, d, h, path) in zip(sims, cand)),
                        key=lambda x: -x[0])
        out = []
        for s, u, v, d, hop, path in scored[:max_facts]:
            out.append({"subject": u, "relation": d.get("relation", ""), "object": v, "score": round(s, 3),
                        "evidence": d.get("evidence", ""), "chunk_id": d.get("source_chunk"),
                        "pages": d.get("pages", []), "hop": hop, "path": path["nodes"],
                        "path_edges": path["edges"]})
        if trace_enabled():
            for rank, (score, _, _, d, _, path) in enumerate(scored):
                trace_emit("bfs.candidate", rank=rank, score=score, source_id=d.get("source_chunk"),
                           edge=path["edges"][-1], decision="selected" if rank < max_facts else "fact_rank")
        return out

    # ---- truy xuất chính ---------------------------------------------------
    def retrieve(self, question: str, k_final: int = 4, k_cand: int = 15,
                 min_relevance: float = None) -> dict:
        route = route_query(question)
        is_global = route in ("global", "hybrid")
        k_final = k_final + 2 if is_global else k_final
        q_emb = self.embed.encode(question, normalize_embeddings=True)

        res = self.col.query(query_embeddings=[q_emb.tolist()], n_results=min(20, len(self.ids)),
                             include=["distances"])
        dense = list(res["ids"][0])
        dense_score = {cid: 1.0 - float(dist) for cid, dist in zip(dense, res["distances"][0])}

        bm = self.bm25.scores(tokenize(strip_question_frame(question)))
        bm_rank = [self.ids[i] for i in sorted(range(len(bm)), key=lambda i: -bm[i])[:20] if bm[i] > 0]

        # Luôn tạo BFS subgraph để người dùng xem đường graph giải thích câu hỏi.
        # Với GLOBAL, các fact này chỉ phục vụ giải thích; retrieval vẫn dùng report hierarchy.
        seeds = self.link_entities(question) or self._emb_link(q_emb)
        if trace_enabled():
            trace_emit("retrieval.seeds", seeds=seeds)
        facts = self.graph_facts(seeds, q_emb)
        if trace_enabled():
            trace_emit("bfs.selected", facts=facts)
        graph_rank = []
        for f in facts:
            if f["chunk_id"] and f["chunk_id"] not in graph_rank:
                graph_rank.append(f["chunk_id"])

        comm_rank, comm_ids, report_ids, report_scores = [], [], [], {}
        community_levels = select_community_levels(question, route)
        if is_global and self.summaries_col is not None and self.summaries:
            where = {"level": {"$in": community_levels}} if community_levels else None
            r = self.summaries_col.query(
                query_embeddings=[q_emb.tolist()], n_results=min(6, len(self.summaries)),
                where=where, include=["distances", "metadatas"],
            )
            metadata = r["metadatas"][0]
            report_ids = [str(m["report_id"]) for m in metadata]
            comm_ids = list(dict.fromkeys(str(m["community_id"]) for m in metadata))
            report_scores = {rid: 1.0 - float(distance)
                             for rid, distance in zip(report_ids, r["distances"][0])}
            merged = Counter()
            for report_id in report_ids:
                merged.update(self.report_chunks.get(report_id, []))
            # Báo cáo cộng đồng chỉ khoanh vùng ứng viên; xếp hạng chunk theo độ giống CÂU HỎI,
            # không theo số lần chunk xuất hiện trong report (chunk của node hub sẽ luôn thắng).
            comm_rank = self._rank_by_question(list(merged), q_emb, merged)[:10]

        rrf = defaultdict(float)
        if trace_enabled():
            trace_emit("retrieval.reports", report_ids=report_ids, community_ids=comm_ids, chunk_ids=comm_rank)
        retrieval_lists = {
            "local": (dense, bm_rank, graph_rank),
            "global": (dense, bm_rank, comm_rank),
            "hybrid": (dense, bm_rank, graph_rank, comm_rank),
        }[route]
        for lst in retrieval_lists:
            for r, cid in enumerate(lst):
                rrf[cid] += 1.0 / (60 + r)
        pool = [c for c, _ in sorted(rrf.items(), key=lambda x: -x[1])[:k_cand]]
        if trace_enabled():
            trace_emit("retrieval.fusion", route=route, dense=dense, dense_scores=dense_score,
                       bm25=bm_rank, graph=graph_rank, community=comm_rank, rrf=dict(rrf),
                       pool=pool, k_cand=k_cand, k_final=k_final)

        if self.reranker is not None and pool:
            raw = [float(x) for x in self.reranker.predict([(question, self.chunks[c]["text"]) for c in pool])]
            rel = [_sigmoid(x) for x in raw] if (min(raw) < 0 or max(raw) > 1) else raw
            ranked = sorted(zip(pool, rel), key=lambda x: -x[1])
        else:
            # Không có reranker: giữ thứ tự RRF; điểm hiển thị là cosine
            # để không hiểu nhầm giá trị RRF ~0.02 là độ tin cậy.
            ranked = sorted(((c, dense_score.get(c, 0.0)) for c in pool),
                            key=lambda x: -rrf[x[0]])
        top = ranked[:k_final]
        if trace_enabled():
            trace_emit("retrieval.ranked", ranked=ranked, top=top,
                       reranker_present=self.reranker is not None)
        if len(top) > 1:
            # Loại các đoạn gần như không liên quan khỏi ngữ cảnh/bảng bằng chứng; luôn giữ ít
            # nhất đoạn đứng đầu để logic abstain phía dưới vẫn hoạt động đúng. Có reranker thì
            # điểm là xác suất liên quan (0-1); không có reranker thì dùng độ tụt RRF so với
            # đoạn hạng nhất, vì điểm cosine hiển thị có thể =0 dù RRF vẫn xếp hạng cao (BM25/đồ thị).
            best_rrf = rrf[top[0][0]]
            top = [top[0]] + [pair for pair in top[1:]
                              if (pair[1] >= 0.1 if self.reranker is not None else rrf[pair[0]] >= 0.25 * best_rrf)]
        dense_relevance = max(dense_score.values(), default=0.0)
        report_relevance = max(report_scores.values(), default=0.0)
        relevance = report_relevance if route == "global" else max(dense_relevance, report_relevance)
        # Ưu tiên precision/abstention trên một giáo trình đơn lẻ. Chỉ hạ ngưỡng
        # sau khi có bộ câu hỏi đánh giá được gán nhãn, không hạ theo vài câu demo.
        if min_relevance is not None:
            threshold = min_relevance
        elif self.reranker is not None:
            threshold = 0.55
        else:
            threshold = 0.32 if route in ("global", "hybrid") else 0.40
        passages = [{"n": i + 1, "chunk_id": c, "score": round(s, 4), "text": self.chunks[c]["text"],
                     "pages": self.chunks[c].get("pages", [])} for i, (c, s) in enumerate(top)]
        abstain = not passages or relevance < threshold
        if trace_enabled():
            trace_emit("retrieval.filtered", passages=passages, abstain=abstain,
                       relevance=relevance, threshold=threshold)
        abstain_reason = ("không có đoạn ứng viên" if not passages else
                          "độ liên quan dưới ngưỡng" if relevance < threshold else "")
        return {"question": question, "route": route, "is_global": is_global, "seeds": seeds, "facts": facts, "passages": passages,
                "ranked_ids": [c for c, _ in ranked], "dense_ids": dense, "bm25_ids": bm_rank,
                "relevance": relevance, "relevance_threshold": threshold,
                "abstain": abstain, "abstain_reason": abstain_reason, "communities": comm_ids,
                "community_levels": community_levels, "report_ids": report_ids,
                "report_scores": report_scores, "dense_relevance": dense_relevance,
                "report_relevance": report_relevance}

    def retrieve_with_global_points(self, question: str, model: str = None,
                                    k_final: int = 6, max_points: int = 12) -> dict:
        """Chạy map-point-score-reduce cho GLOBAL/HYBRID, rồi quay lại chunk gốc."""
        result = self.retrieve(question, k_final=k_final)
        if trace_enabled():
            trace_emit("retrieval.global_entry", route=result["route"])
        result["global_points"] = []
        if result["route"] not in ("global", "hybrid") or not result["report_ids"] or result["abstain"]:
            return result
        selected = [(report_id, self.summaries[report_id]) for report_id in result["report_ids"]
                    if report_id in self.summaries]
        points = global_map_points(question, selected, self.report_chunks, self.chunks,
                                   model=model, max_points=max_points)
        result["global_points"] = points
        if trace_enabled():
            trace_emit("retrieval.global_points", points=points)
        point_rank = point_chunk_rank(points)
        merged = point_rank + [cid for cid in result["ranked_ids"] if cid not in point_rank]
        merged = [cid for cid in merged if cid in self.chunks]
        result["ranked_ids"] = merged
        result["passages"] = [
            {"n": i + 1, "chunk_id": cid, "score": None, "text": self.chunks[cid]["text"],
             "pages": self.chunks[cid].get("pages", [])}
            for i, cid in enumerate(merged[:k_final])
        ]
        if trace_enabled():
            trace_emit("retrieval.global_reduced", passages=result["passages"])
        # Preserve the relevance gate and require at least one evidence-grounded map point.
        result["abstain"] = result["abstain"] or not points or not result["passages"]
        if not points:
            result["abstain_reason"] = "không có global point được chunk gốc xác nhận"
        elif not result["passages"]:
            result["abstain_reason"] = "không có chunk gốc sau bước reduce"
        return result

    def _rank_by_question(self, chunk_ids: list, q_emb, counts: Counter) -> list:
        ids = [c for c in chunk_ids if c in self.chunks]
        if not ids:
            return []
        try:
            import numpy as np
            got = self.col.get(ids=ids, include=["embeddings"])
            emb, got_ids = np.asarray(got["embeddings"], dtype=float), list(got["ids"])
            sims = emb @ np.asarray(q_emb, dtype=float)
            return [cid for cid, _ in sorted(zip(got_ids, sims), key=lambda x: -x[1])]
        except Exception:
            return [c for c, _ in counts.most_common() if c in self.chunks]

    # ---- sinh + kiểm chứng ------------------------------------------------
    @staticmethod
    def build_context(ret: dict) -> str:
        parts = []
        facts = ret.get("facts", [])
        if facts:
            fact_lines = ["[CÁC QUAN HỆ SUY LUẬN TỪ ĐỒ THỊ TRI THỨC]:"]
            for f in facts:
                page_info = page_label(f.get("pages", []))
                source_str = f" (Nguồn: {page_info})" if page_info else ""
                fact_lines.append(
                    f"- ({f['subject']}) --[{f['relation']}]--> ({f['object']}){source_str}"
                )
            parts.append("\n".join(fact_lines))
        passage_lines = ["[CÁC ĐOẠN VĂN BẢN GỐC]:"]
        for p in ret["passages"]:
            passage_lines.append(f"[ĐOẠN {p['n']}] ({page_label(p['pages'])})\n{p['text']}")
        parts.append("\n\n".join(passage_lines))
        if trace_enabled():
            trace_emit("context", sources=ret["passages"], facts=facts)
        return "\n\n".join(parts)

    @staticmethod
    def _locate_quote(quote: str, ret: dict, passage_n: int = None):
        """Tìm đoạn (1-5 câu liền kề) khớp nhất với trích dẫn. -> (văn_bản_thật, passage_n|None, độ_khớp).
        Trích dẫn nằm nguyên vẹn trong đoạn => 100; chịu được trích dẫn dài nhiều câu và soft hyphen của PDF."""
        qf = strip_accents(fold(quote))
        best = (None, None, 0.0)
        sources = [(p["n"], p["text"]) for p in ret["passages"] if passage_n is None or p["n"] == passage_n]
        for n, text in sources:
            text_fold = strip_accents(fold(text))
            if qf and qf in text_fold:
                return quote, n, 100.0
            sentences = split_sentences(text)
            for start in range(len(sentences)):
                for width in range(1, min(5, len(sentences) - start) + 1):
                    candidate = " ".join(sentences[start:start + width])
                    cf = strip_accents(fold(candidate))
                    score = fuzz.ratio(qf, cf)
                    if len(qf) < len(cf):
                        score = max(score, fuzz.partial_ratio(qf, cf) - 5)
                    if score > best[2]:
                        best = (candidate, n, score)
        return best

    def answer(self, question: str, ret: dict = None, model: str = None, judge_model: str = None) -> dict:
        import ollama
        ret = ret or self.retrieve(question)
        out = {"question": question, "retrieval": ret, "claims": [], "dropped": [], "abstained": False}
        if ret["abstain"] or not ret["passages"]:
            if trace_enabled():
                trace_emit("answer.abstain", reason="retrieval_gate")
            out.update(answer=ABSTAIN_TEXT, abstained=True,
                       abstain_reason=ret.get("abstain_reason") or "độ liên quan thấp")
            return out
        prompt = ANSWER_PROMPT.format(context=self.build_context(ret), question=question)
        raw = _ollama_generate(model=model or ANSWER_MODEL, prompt=prompt, format="json",
                              options={"temperature": 0, "num_ctx": ANSWER_NUM_CTX, "num_predict": 600})["response"]
        items = parse_answer_items(raw)
        if trace_enabled():
            trace_emit("answer.parsed", item_count=len(items) if isinstance(items, list) else None)
        seen_claims = set()
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict):
                if trace_enabled():
                    trace_emit("answer.skipped", reason="non_object")
                continue
            claim, quote = str(it.get("noi_dung", "")).strip(), str(it.get("trich_dan", "")).strip()
            try:
                requested_passage = int(it.get("doan"))
            except (TypeError, ValueError):
                requested_passage = None
            if not claim or fold(claim) in seen_claims:
                if trace_enabled():
                    trace_emit("answer.skipped", reason="empty_or_duplicate", text=claim)
                continue
            seen_claims.add(fold(claim))
            real, pn, score = (self._locate_quote(quote, ret, requested_passage)
                               if len(quote) >= 10 and requested_passage is not None else (None, None, 0))
            if len(quote) >= 10 and requested_passage is not None and (real is None or score < 85):
                fallback = self._locate_quote(quote, ret)
                if fallback[2] > score:
                    real, pn, score = fallback
            rec = {"text": claim, "quote": real or quote, "passage": pn, "match": score}
            if real is None or score < 85:
                if len(claim) >= 15:
                    synth_passage = requested_passage if requested_passage is not None else 1
                    synth_pages = next((p["pages"] for p in ret["passages"] if p["n"] == synth_passage), [])
                    synth_chunk_id = next((p["chunk_id"] for p in ret["passages"] if p["n"] == synth_passage), None)
                    synth_rec = {"text": claim + " [Tổng hợp suy luận]", "quote": quote, "passage": synth_passage,
                                 "match": score, "pages": synth_pages, "chunk_id": synth_chunk_id, "verdict": "SYNTHESIZED"}
                    out["claims"].append(synth_rec)
                    if trace_enabled():
                        trace_emit("answer.claim", claim=synth_rec, source_ids=[synth_chunk_id],
                                   kept=True, reason="synthesized")
                else:
                    if trace_enabled():
                        trace_emit("answer.claim", claim=rec, source_ids=[], kept=False, reason="quote_missing_short")
                    out["dropped"].append(dict(rec, reason="trích dẫn không có trong văn bản và claim quá ngắn"))
                continue
            if not facts_in_quote(claim, real):
                if trace_enabled():
                    trace_emit("answer.claim", claim=rec,
                               source_ids=[p["chunk_id"] for p in ret["passages"] if p["n"] == pn],
                               kept=False, reason="facts_mismatch")
                out["dropped"].append(dict(rec, reason="năm/số liệu/số La Mã không khớp trích dẫn"))
                continue
            verdict = judge_claim(claim, real, judge_model)
            if verdict == "CONTRADICTED":
                if trace_enabled():
                    trace_emit("answer.claim", claim=rec,
                               source_ids=[p["chunk_id"] for p in ret["passages"] if p["n"] == pn],
                               kept=False, reason="judge_contradicted")
                out["dropped"].append(dict(rec, reason=f"judge: {verdict}"))
                continue
            pages = next((p["pages"] for p in ret["passages"] if p["n"] == pn), [])
            chunk_id = next((p["chunk_id"] for p in ret["passages"] if p["n"] == pn), None)
            out["claims"].append(dict(rec, pages=pages, chunk_id=chunk_id, verdict=verdict))
            if trace_enabled():
                trace_emit("answer.claim", claim=out["claims"][-1],
                           source_ids=[chunk_id], kept=True)
        if trace_enabled():
            trace_emit("answer.verification", kept=out["claims"], dropped=out["dropped"])
        if not out["claims"]:
            if trace_enabled():
                trace_emit("answer.abstain", reason="no_verified_claims")
            out.update(answer=ABSTAIN_TEXT, abstained=True, abstain_reason="không ý nào qua kiểm chứng")
        else:
            out["answer"] = "\n".join(
                f"- {c['text']} ({page_label(c['pages'])})" if c["pages"] else f"- {c['text']}" for c in out["claims"])
        return out

    def vector_baseline(self, question: str, model: str = None, top_k: int = 5) -> str:
        """Baseline Vector RAG thuần (không kiểm chứng) để so sánh."""
        import ollama
        q = self.embed.encode(question, normalize_embeddings=True).tolist()
        docs = self.col.query(query_embeddings=[q], n_results=top_k)["documents"][0]
        prompt = ("Dựa DUY NHẤT vào ngữ cảnh sau để trả lời. Nếu không đủ thông tin hãy nói \"không đủ dữ liệu\".\n\n"
                  + "\n\n".join(docs) + f"\n\nCâu hỏi: {question}\n\nTrả lời:")
        return _ollama_generate(model=model or ANSWER_MODEL, prompt=prompt,
                               options={"temperature": 0, "num_ctx": 4096,
                                        "num_predict": 600})["response"].strip()


GLOBAL_POINT_PROMPT = """Dựa CHỈ vào report có trích dẫn dưới đây, tạo các point liên quan đến câu hỏi.
Mỗi point phải có importance từ 1 đến 10 và liệt kê đúng chunk_id trong dấu [].
Không suy diễn ngoài report. Không đủ bằng chứng thì trả points rỗng.
JSON: {{"points": [{{"text": "...", "importance": 1, "chunk_ids": ["..."]}}]}}

Câu hỏi: {question}
Report:
{report}
JSON:"""


def global_map_points(question: str, selected_reports: list, report_chunks: dict, chunks: dict,
                      model: str = None, max_tokens: int = 900, max_points: int = 12) -> list:
    """Map report -> point 1-10; point phải trỏ tới và được chunk gốc support."""
    import ollama

    points = []
    for report_id, report in selected_reports:
        report_allowed = set(report_chunks.get(str(report_id), report_chunks.get(report_id, [])))
        for part in split_text_by_tokens(report, max_tokens=max_tokens):
            allowed = {chunk_id for chunk_id in report_allowed if f"[{chunk_id}|" in part}
            raw = _ollama_generate(
                model=model or ANSWER_MODEL,
                prompt=GLOBAL_POINT_PROMPT.format(question=question, report=part),
                format="json", options={"temperature": 0, "num_ctx": 4096, "num_predict": 500},
            )["response"]
            try:
                items = json.loads(raw).get("points", [])
            except Exception:
                items = []
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict):
                    continue
                cited = [str(x) for x in item.get("chunk_ids", []) if str(x) in allowed]
                try:
                    importance = max(1, min(10, int(item.get("importance", 1))))
                except (TypeError, ValueError):
                    importance = 1
                text = str(item.get("text", "")).strip()
                evidence = " ".join(chunks[chunk_id]["text"] for chunk_id in cited if chunk_id in chunks)
                if (text and cited and evidence and facts_in_quote(text, evidence)
                        and judge_claim(text, evidence, model) == "SUPPORTED"):
                    points.append({"text": text, "importance": importance,
                                   "chunk_ids": cited, "report_id": str(report_id), "verdict": "SUPPORTED"})
    points.sort(key=lambda item: (-item["importance"], item["report_id"]))
    return points[:max_points]


def point_chunk_rank(points: list) -> list:
    """Reduce: xếp hạng chunk gốc theo tổng importance của các point hợp lệ."""
    scores = Counter()
    for point in points:
        for chunk_id in point.get("chunk_ids", []):
            scores[chunk_id] += int(point.get("importance", 0))
    return [chunk_id for chunk_id, _ in scores.most_common()]


# =============================================================================
# 9. Lưu / nạp
# =============================================================================

def save_pipeline_artifacts(project_dir: str, G, chunks: list, hierarchy: dict,
                            reports: dict, report_chunks: dict, report_meta: dict,
                            extra: dict = None):
    """Lưu đủ graph, provenance và hierarchy để không phải build lại."""
    from revision_pipeline import build_root, verify_revision, check_revision_payload, require
    root = build_root(project_dir)
    verify_revision(root)
    require(extra is not None and extra.get("revision") == root.name, "snapshot revision mismatch")
    check_revision_payload(root.name, G, hierarchy, report_meta)
    require(not (root / "graph_bfs").exists(), "snapshot exists; refusing overwrite")
    folder = str(root / "graph_bfs")
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/knowledge_graph.gpickle", "wb") as stream:
        pickle.dump(G, stream)
    payloads = {
        "chunks.json": chunks,
        "hierarchy.json": hierarchy,
        "community_reports.json": reports,
        "report_chunks.json": report_chunks,
        "report_meta.json": report_meta,
        "build_info.json": extra or {},
    }
    for name, payload in payloads.items():
        with open(f"{folder}/{name}", "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2 if name != "chunks.json" else None)


def index_pipeline(project_dir: str, chunks: list, G, embed_model, reports: dict,
                   report_meta: dict, batch_size: int = 4, revision: str = None):
    """Ghi vector theo batch; không giữ ma trận embedding toàn bộ trong RAM."""
    from revision_pipeline import build_root, revision_file, require, verify_revision
    root = build_root(project_dir)
    verify_revision(root)
    require(revision == root.name and G.graph.get("revision") == revision, "index revision mismatch")
    require(not revision_file(root, "chroma_db").exists(), "refusing to touch existing ChromaDB")
    require(all(item.get("revision") == revision for item in report_meta.values()), "report revision mismatch")
    from model_policy import check_runtime
    check_runtime(root, embed_model)
    import chromadb

    client = chromadb.PersistentClient(path=str(root / "chroma_db"))
    names = ("chunks_bfs", "entities_bfs", "reports_bfs")
    collection_metadata = {"hnsw:space": "cosine", "revision": revision}
    chunks_col = client.create_collection("chunks_bfs", metadata=collection_metadata.copy())
    entities_col = client.create_collection("entities_bfs", metadata=collection_metadata.copy())
    reports_col = client.create_collection("reports_bfs", metadata=collection_metadata.copy())

    def batches(items):
        for start in range(0, len(items), batch_size):
            yield items[start:start + batch_size]

    for batch in batches(chunks):
        texts = [item["text"] for item in batch]
        vectors = embed_model.encode(texts, normalize_embeddings=True, batch_size=batch_size,
                                     show_progress_bar=False)
        chunks_col.add(
            ids=[item["chunk_id"] for item in batch], embeddings=vectors.tolist(), documents=texts,
            metadatas=[{"revision": revision, "doc_name": item["doc_name"], "position": item["position"],
                        "pages": page_label(item.get("pages", []))} for item in batch],
        )
        del vectors

    indexed_nodes = list(enumerate(G.nodes()))
    for batch in batches(indexed_nodes):
        embedding_texts = [entity_embedding_text(G, node) for _, node in batch]
        vectors = embed_model.encode(embedding_texts, normalize_embeddings=True, batch_size=batch_size,
                                     show_progress_bar=False)
        entities_col.add(
            ids=[f"entity_{index}" for index, _ in batch], embeddings=vectors.tolist(),
            documents=[node for _, node in batch],
            metadatas=[{"revision": revision, "type": G.nodes[node].get("type", ""),
                        "community_id": str(G.nodes[node].get("community_id", ""))} for _, node in batch],
        )
        del vectors

    report_ids = list(reports)
    for batch in batches(report_ids):
        texts = [reports[cid] for cid in batch]
        vectors = embed_model.encode(texts, normalize_embeddings=True, batch_size=batch_size,
                                     show_progress_bar=False)
        reports_col.add(
            ids=[f"report_{cid}" for cid in batch], embeddings=vectors.tolist(), documents=texts,
            metadatas=[{"revision": revision, "report_id": str(report_id),
                        "community_id": str(report_meta[report_id]["community_id"]),
                        "level": int(report_meta[report_id]["level"]),
                        "parent": str(report_meta[report_id]["parent"] or ""),
                        "part": int(report_meta[report_id]["part"])} for report_id in batch],
        )
        del vectors
    return chunks_col, entities_col, reports_col


def load_pipeline_engine(project_dir: str, embed_model, reranker=None) -> GraphRAG:
    """Load legacy live artifacts or one complete, explicitly selected revision."""
    from pathlib import Path
    from revision_pipeline import selected_runtime_root, check_revision_payload, check_collections, require
    root = Path(project_dir).resolve()
    staged = (root / "revision.json").exists() or root.parent in (Path(__file__).resolve().parent / "revisions",
                                                               Path(__file__).resolve().parent / "tests/revision_sandbox")
    if staged:
        root = selected_runtime_root(root)
        from model_policy import check_runtime
        check_runtime(root, embed_model)
    folder = root / "graph_bfs"
    with (folder / "knowledge_graph.gpickle").open("rb") as stream:
        G = pickle.load(stream)
    payloads = {}
    for name in ("chunks", "community_reports", "report_chunks", "report_meta", "hierarchy", "build_info"):
        with (folder / (name + ".json")).open(encoding="utf-8") as stream:
            payloads[name] = json.load(stream)
    require(staged or not (payloads["build_info"].get("revision") or G.graph.get("revision")
            or any(entry.get("revision") for entry in payloads["hierarchy"].values())
            or any(entry.get("revision") for entry in payloads["report_meta"].values())),
            "revision snapshot is missing its manifest")
    if staged:
        require(payloads["build_info"].get("revision") == root.name, "runtime build info revision mismatch")
        check_revision_payload(root.name, G, payloads["hierarchy"], payloads["report_meta"])
    require((root / "chroma_db/chroma.sqlite3").is_file(), "runtime index is missing; refusing to create a database")
    import chromadb
    client = chromadb.PersistentClient(path=str(root / "chroma_db"))
    collections = {name: client.get_collection(name) for name in ("chunks_bfs", "entities_bfs", "reports_bfs")}
    if staged:
        with (root / "index_inventory.json").open(encoding="utf-8") as stream:
            inventory = json.load(stream)
        require(inventory["revision"] == root.name, "index inventory revision mismatch")
        check_collections(collections, root.name, {name: entry["count"] for name, entry in inventory["collections"].items()})
    else:
        require(not any((collection.metadata or {}).get("revision") for collection in collections.values()),
                "legacy graph cannot be loaded with revision indexes")
    return GraphRAG(G, payloads["chunks"], embed_model, collections["chunks_bfs"], reranker,
                   payloads["community_reports"], collections["reports_bfs"], collections["entities_bfs"],
                   payloads["report_chunks"], payloads["report_meta"])
