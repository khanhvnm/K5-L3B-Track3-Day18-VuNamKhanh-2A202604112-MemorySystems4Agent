from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: fact mới được gộp (union) với fact cũ thay vì ghi đè.
LIST_FIELDS = {"response_style": 8, "interests": 8}
LIST_SEP = ", "


# --------------------------------------------------------------------------------------
# Token estimator
# --------------------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ~4 ký tự / token sau khi chuẩn hoá khoảng trắng.

    Dùng chung cho cả hai agent và benchmark nên mọi phép so sánh cùng một thước đo.
    Đây không phải tokenizer thật của model (tiếng Việt có dấu thường tốn token hơn).
    """

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


# --------------------------------------------------------------------------------------
# Fact helpers
# --------------------------------------------------------------------------------------


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def merge_facts(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Gộp fact: field đơn thì fact mới thay fact cũ (correction); field danh sách thì union."""

    merged = dict(old)
    for key, value in new.items():
        value = normalize_text(value)
        if not value:
            continue
        if key in LIST_FIELDS and merged.get(key):
            items = _split_list(merged[key])
            seen = {item.casefold() for item in items}
            for item in _split_list(value):
                if item.casefold() not in seen:
                    items.append(item)
                    seen.add(item.casefold())
            merged[key] = LIST_SEP.join(items[-LIST_FIELDS[key]:])
        else:
            merged[key] = value
    return merged


def format_facts(facts: dict[str, str]) -> str:
    """Chuỗi một dòng cho prompt/summary, theo thứ tự PROFILE_FIELDS."""

    ordered = [key for key in PROFILE_FIELDS if key in facts] + [k for k in facts if k not in PROFILE_FIELDS]
    return "; ".join(f"{PROFILE_FIELDS.get(key, key)}: {facts[key]}" for key in ordered)


# --------------------------------------------------------------------------------------
# Persistent profile store
# --------------------------------------------------------------------------------------

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_FACT_LINE = re.compile(r"^- (?P<label>[^\n]*?) \((?P<key>[a-z_]+)\): (?P<value>.*)$", re.MULTILINE)
# Header ngắn: User.md được nạp vào prompt ở mọi lượt nên mỗi byte đều là chi phí lặp lại.
PROFILE_HEADER = "# User.md\n\n"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<user>/User.md`.

    ID an toàn (chữ/số, `_ . -`, không bắt đầu bằng dấu chấm, không có `..`) được dùng trực
    tiếp làm tên thư mục. ID khác được chuẩn hoá thành `_<slug>-<sha256[:12]>`: tiền tố `_`
    không thể là ID an toàn nên hai user khác nhau không bao giờ trùng file, và không có
    ký tự phân cách đường dẫn nào lọt vào tên thư mục.
    """

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_ID.match(user_id) and ".." not in user_id:
            folder = user_id
        else:
            slug = re.sub(r"[^A-Za-z0-9]+", "-", user_id).strip("-")[:32] or "user"
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
            folder = f"_{slug}-{digest}"
        root = self.root_dir.resolve()
        path = (root / folder / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ thêm, về lý thuyết không xảy ra
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để Windows không đổi \n thành \r\n (file_size phải khớp nội dung).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # ---- helpers có cấu trúc trên nền markdown ----

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng `- Nhãn (key): giá trị` trong User.md thành dict."""

        return {m.group("key"): m.group("value").strip() for m in _FACT_LINE.finditer(self.read_text(user_id))}

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Ghi fact vào User.md. Fact đã có thì sửa đúng dòng đó (edit), chưa có thì thêm dòng.

        Trả về True nếu file thay đổi.
        """

        if not updates:
            return False
        current = self.facts(user_id)
        merged = merge_facts(current, updates)
        changed = False
        content = self.read_text(user_id)
        if not content.strip():
            content = PROFILE_HEADER
            self.write_text(user_id, content)
            changed = True
        for key, value in merged.items():
            if current.get(key) == value:
                continue
            line = f"- {PROFILE_FIELDS.get(key, key)} ({key}): {value}"
            if key in current:
                old_line = f"- {PROFILE_FIELDS.get(key, key)} ({key}): {current[key]}"
                if self.edit_text(user_id, old_line, line):
                    changed = True
                    continue
            content = self.read_text(user_id)
            if not content.endswith("\n"):
                content += "\n"
            self.write_text(user_id, content + line + "\n")
            changed = True
        return changed


# --------------------------------------------------------------------------------------
# Fact extraction (heuristic, tiếng Việt)
# --------------------------------------------------------------------------------------

_QUESTION_PHRASES = re.compile(
    r"\b(?:là gì|là ai|tên gì|nghề gì|con gì|món gì|ở đâu|đâu mới là|như thế nào|thế nào|bao nhiêu|"
    r"được không|phải không|có biết)\b"
)
_REQUEST_START = re.compile(
    r"(?:^|[,;:]\s*)(?:bạn\s+)?(?:hãy\s+)?(?:thử\s+)?(?:nhắc(?: lại)?|nhớ lại|kể lại|tóm tắt)\s+(?:giúp|giùm|cho|xem|về|ngắn|tên|lại)"
)
_HYPOTHETICAL_START = re.compile(r"^(?:nếu|giả sử|lỡ|khi nào)\b")

# Ranh giới mệnh đề để xét ngữ cảnh cục bộ quanh một giá trị.
_CLAUSE_BOUNDARY = re.compile(r"[,;:]|\s(?:nhưng|chứ|tuy nhiên|song)\s|(?<!không)(?<!chưa)\scòn\s")
# Ngữ cảnh phía trước khiến giá trị là thông tin cũ / phủ định / giả định.
_NEGATIVE_PREFIX = re.compile(
    r"\b(?:không|chưa|chẳng|đừng|lúc đầu|ban đầu|trước đó|trước đây|từng|đùa|giả sử|hay là)\b"
)
# Ngữ cảnh phía sau khiến giá trị là nhiễu (đi họp, công tác, câu đùa...).
_NOISE_SUFFIX = re.compile(
    r"\b(?:chỉ là|chỉ để|đi họp|họp|công tác|du lịch|câu đùa|đùa|thông tin cũ|không phải)\b"
)
_NOISE_PREFIX = re.compile(r"\b(?:đi họp|họp|công tác|du lịch|ghé|thăm)\b")
# Lời khuyên / dự định / lời người khác nói: chưa phải fact hiện tại của user.
_HEARSAY_PREFIX = re.compile(r"\b(?:nên|bảo|khuyên|định|sẽ|muốn|dự định|có thể|hay là)\b")
# Mệnh đề phía sau trỏ ngược lại phủ nhận: "..., nhưng đó chỉ là câu đùa".
_BACKREF_NOISE = re.compile(
    r"\b(?:đó|đấy|điều đó|chuyện đó|vụ đó)\s+(?:chỉ\s+)?(?:là\s+)?(?:một\s+)?"
    r"(?:câu đùa|nói đùa|đùa|chuyến công tác|công tác|chuyến đi|đi họp|du lịch)"
)


def _refuted_later(sentence: str, end: int) -> bool:
    return bool(_BACKREF_NOISE.search(sentence.casefold(), end))

_VALUE_CUT = re.compile(
    r"[.,;!?()]|\s(?:như|nhưng|vì|để|khi|hơn là|mỗi|và đang|và thấy|nhé|nha|rồi|chứ|còn|trong|từ)\b"
)


def _is_question(sentence: str) -> bool:
    lowered = sentence.casefold().strip()
    if lowered.endswith("?"):
        return True
    if _REQUEST_START.search(lowered):
        return True
    if _QUESTION_PHRASES.search(lowered):
        return True
    return bool(re.search(r"\bcó\b.*\bkhông[.!]?$", lowered))


def _clause_bounds(sentence: str, start: int, end: int) -> tuple[str, str]:
    """Trả về (phần mệnh đề trước giá trị, phần mệnh đề sau giá trị), đã casefold."""

    clause_start = 0
    for m in _CLAUSE_BOUNDARY.finditer(sentence, 0, start):
        clause_start = m.end()
    m = _CLAUSE_BOUNDARY.search(sentence, end)
    clause_end = m.start() if m else len(sentence)
    return sentence[clause_start:start].casefold(), sentence[end:clause_end].casefold()


def _cut_value(text: str, max_words: int = 6) -> str:
    m = _VALUE_CUT.search(text)
    value = text[: m.start()] if m else text
    words = value.split()
    if not words or len(words) > max_words:
        return ""
    return " ".join(words)


def _capitalized_run(text: str, max_words: int = 4) -> str:
    """Lấy chuỗi từ viết hoa liên tiếp ở đầu `text` (tên riêng)."""

    words: list[str] = []
    for raw in text.split():
        token = raw.strip("\"'“”()")
        stripped = token.rstrip(".,;:!?")
        if not stripped or not stripped[0].isupper():
            break
        words.append(stripped)
        if stripped != token or len(words) >= max_words:
            break
    return " ".join(words)


# ---- name ----
_NAME_PATTERNS = [
    re.compile(r"\b(?:mình|tôi|em|tớ)\s+tên\s+(?:là\s+)?", re.IGNORECASE),
    re.compile(r"\btên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+(?:là\s+)?", re.IGNORECASE),
    re.compile(r"(?:^|[:;,]\s*)tên\s+(?:là\s+)?", re.IGNORECASE),
    re.compile(r"\b(?:[Mm]ình|[Tt]ôi|[Ee]m|[Tt]ớ)\s+là\s+(?=[A-ZĐÀ-Ỹ])"),
]


def _extract_name(sentence: str) -> str | None:
    for pattern in _NAME_PATTERNS:
        for m in pattern.finditer(sentence):
            prefix, _ = _clause_bounds(sentence, m.start(), m.end())
            if _NEGATIVE_PREFIX.search(prefix):
                continue
            if _ROLE_EN.match(sentence[m.end():]):  # "Mình là MLOps engineer" không phải tên
                continue
            name = _capitalized_run(sentence[m.end():])
            if name:
                return name
    return None


# ---- location ----
_LOCATION_CUE = re.compile(
    r"(?:\bở|\bsống|\btại|\bchuyển\s+(?:về|ra|vào|đến|tới|sang)|\bsang|\bvề)\s*$"
)
_LOCATION_IS_CUE = re.compile(r"\b(?:nơi ở|sống)\b.*\b(?:là|:)\s*$")
_LOCATION_FALLBACK = re.compile(r"\b(?:sống|đang ở|hiện ở|chuyển về|chuyển đến)\s+(?:tại\s+|ở\s+)?(?=[A-ZĐÀ-Ỹ])")


def _location_candidates(sentence: str) -> list[tuple[str, int, int]]:
    found = [(name, pos, pos + len(name)) for name, pos in find_known_locations(sentence)]
    known_spans = {pos for _, pos, _ in found}
    for m in _LOCATION_FALLBACK.finditer(sentence):
        if m.end() in known_spans:
            continue
        name = _capitalized_run(sentence[m.end():], max_words=3)
        if name:
            found.append((name, m.end(), m.end() + len(name)))
    return sorted(found, key=lambda item: item[1])


def _extract_location(sentence: str) -> str | None:
    chosen = None
    for name, start, end in _location_candidates(sentence):
        prefix, suffix = _clause_bounds(sentence, start, end)
        if re.search(r"\btừ\s*$", prefix):  # "từ Huế sang Đà Nẵng": Huế là nơi cũ
            continue
        if not (_LOCATION_CUE.search(prefix) or _LOCATION_IS_CUE.search(prefix)):
            continue
        if _NEGATIVE_PREFIX.search(prefix) or _NOISE_PREFIX.search(prefix) or _NOISE_SUFFIX.search(suffix):
            continue
        if _HEARSAY_PREFIX.search(prefix) or _refuted_later(sentence, end):
            continue
        chosen = name  # giữ giá trị khẳng định cuối cùng trong câu
    return chosen


# ---- profession ----
_ROLE_NOUNS = (
    "engineer|developer|dev|manager|scientist|designer|analyst|architect|researcher|consultant|"
    "tester|intern|lead|PM|CTO|CEO|founder"
)
_ROLE_EN = re.compile(r"(?<!\S)((?:[A-Za-z][A-Za-z0-9+#./-]*\s+){0,2}(?:" + _ROLE_NOUNS + r"))\b", re.IGNORECASE)
_ROLE_VI = re.compile(
    r"(kỹ sư(?:\s+[^\s,.;!?]+){0,2}|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|sinh viên|"
    r"nhà nghiên cứu|kế toán|luật sư|nhà thiết kế)",
    re.IGNORECASE,
)
_ASCII_VI_STOP = {"sang", "cho", "con", "em", "anh", "hay", "ra", "vao", "ve", "tu", "la", "lam", "van", "mot", "o"}
# Cue phải đứng ngay trước chức danh: "làm X", "là X", "nghề X", "chuyển sang X".
_PROFESSION_CUE = re.compile(r"\b(?:làm|là|nghề|nghiệp|sang|vị trí|chức danh)(?:\s+(?:một|1|nghề))?\s*$")


def _extract_profession(sentence: str) -> str | None:
    chosen = None
    for pattern in (_ROLE_EN, _ROLE_VI):
        for m in pattern.finditer(sentence):
            words = m.group(1).split()
            while len(words) > 1 and words[0].casefold() in _ASCII_VI_STOP:
                words.pop(0)
            role = " ".join(words)
            start = m.end(1) - len(role)
            prefix, suffix = _clause_bounds(sentence, start, m.end(1))
            if not _PROFESSION_CUE.search(prefix):
                continue
            if re.search(r"\btừ\s*$", prefix):
                continue
            if _NEGATIVE_PREFIX.search(prefix) or _NOISE_SUFFIX.search(suffix):
                continue
            if _HEARSAY_PREFIX.search(prefix) or _refuted_later(sentence, m.end(1)):
                continue
            chosen = (start, role) if chosen is None or start > chosen[0] else chosen
    return chosen[1] if chosen else None


# ---- response style ----
_STYLE_TRIGGER = re.compile(r"\b(?:trả lời|giải thích|style|trình bày|văn phong|cách nói)\b")
_STYLE_KEYWORDS = [
    (re.compile(r"\b(\d+)\s*bullet"), lambda m: f"{m.group(1)} bullet"),
    (re.compile(r"\bbullet"), lambda m: "bullet"),
    (re.compile(r"\bngắn gọn|\bngắn\b|\bgọn\b"), lambda m: "ngắn gọn"),
    (re.compile(r"\brõ ý"), lambda m: "rõ ý"),
    (re.compile(r"\bcó cấu trúc"), lambda m: "có cấu trúc"),
    (re.compile(r"\bví dụ\s+(thực tế|thực chiến|số liệu|minh họa|cụ thể)"), lambda m: f"có ví dụ {m.group(1)}"),
    (re.compile(r"\btrade-off"), lambda m: "nhấn trade-off"),
]


def _extract_style(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if not _STYLE_TRIGGER.search(lowered):
        return None
    found: list[str] = []
    for pattern, render in _STYLE_KEYWORDS:
        for m in pattern.finditer(lowered):
            before = lowered[max(0, m.start() - 12): m.start()]
            if re.search(r"\b(?:không|đừng|bỏ)\b", before):
                continue
            value = render(m)
            # "3 bullet" đã bao hàm "bullet"
            if value == "bullet" and any(v.endswith(" bullet") for v in found):
                continue
            if value not in found:
                found.append(value)
            break
    return LIST_SEP.join(found) if found else None


# ---- interests ----
_INTEREST_CUE = re.compile(r"(?<!yêu )(?<!ưa )(?<!giải )(?<!không )\b(?:thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới|về))?|đam mê)\s+")
_INTEREST_SKIP = re.compile(r"^(?:cách|câu|kiểu|style|khi|lúc|là|được|hơn|nhất)\b")


def _extract_interests(sentence: str) -> str | None:
    items: list[str] = []
    for m in _INTEREST_CUE.finditer(sentence):
        prefix, _ = _clause_bounds(sentence, m.start(), m.end())
        if re.search(r"\b(?:không|chưa|đừng)\s*$", prefix):
            continue
        rest = sentence[m.end():]
        stop = re.search(r"[.;!?]|\s(?:vì|để|khi|hơn là|nhưng)\b", rest)
        rest = rest[: stop.start()] if stop else rest
        for raw in re.split(r",|\svà\s", rest):
            item = re.sub(r"^(?:và|cả|các|về|đến|tới|nhiều)\s+", "", raw.strip())
            if not item or _INTEREST_SKIP.match(item.casefold()) or len(item.split()) > 4:
                continue
            items.append(item)
    return LIST_SEP.join(dict.fromkeys(items)) if items else None


# ---- favorite drink / food / pet ----
_DRINK = re.compile(r"(?:đồ uống|thức uống|nước uống)\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+\w+)?\s+(?:là|:)\s+|\b(?:thích uống|hay uống|vẫn uống|thường uống|mê uống)\s+", re.IGNORECASE)
_FOOD = re.compile(r"\bmón(?:\s+ăn)?\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+\w+)?\s+(?:là|:)\s+|\b(?:thích ăn|mê ăn)\s+", re.IGNORECASE)
_PET = re.compile(r"\bnuôi\s+")


def _extract_after(pattern: re.Pattern[str], sentence: str) -> str | None:
    for m in pattern.finditer(sentence):
        prefix, _ = _clause_bounds(sentence, m.start(), m.end())
        if _NEGATIVE_PREFIX.search(prefix):
            continue
        value = _cut_value(sentence[m.end():])
        if value:
            return value
    return None


def _extract_pet(sentence: str) -> str | None:
    for m in _PET.finditer(sentence):
        prefix, _ = _clause_bounds(sentence, m.start(), m.end())
        if _NEGATIVE_PREFIX.search(prefix):
            continue
        rest = re.sub(r"^(?:(?:một|1|hai|2|bé|con|chú|em|cô)\s+)+", "", sentence[m.end():])
        value = _cut_value(rest)
        if value:
            return value
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển tin nhắn thô thành fact ổn định có cấu trúc theo `PROFILE_FIELDS`.

    Quy tắc:
    1. Tách câu, bỏ câu hỏi / yêu cầu nhắc lại (không lưu câu hỏi thành fact).
    2. Câu giả định ("Nếu...") không ghi tên / nơi ở / nghề.
    3. Mỗi giá trị được xét trong mệnh đề của nó: bị phủ định ("không còn", "lúc đầu"), là nơi
       cũ ("từ X sang Y") hoặc là nhiễu ("chỉ là nơi đi họp", "câu đùa") thì bỏ qua.
    4. Trong một tin nhắn, câu sau ghi đè câu trước (đính chính trong cùng tin nhắn).
    """

    facts: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        lowered = sentence.casefold()
        found: dict[str, str | None] = {
            "response_style": _extract_style(sentence),
            "interests": _extract_interests(sentence),
            "favorite_drink": _extract_after(_DRINK, sentence),
            "favorite_food": _extract_after(_FOOD, sentence),
            "pet": _extract_pet(sentence),
        }
        if not _HYPOTHETICAL_START.match(lowered):
            found["name"] = _extract_name(sentence)
            found["location"] = _extract_location(sentence)
            found["profession"] = _extract_profession(sentence)
        facts = merge_facts(facts, {k: v for k, v in found.items() if v})
    return facts


# --------------------------------------------------------------------------------------
# Hỏi → field cần trả lời (dùng chung cho cả hai agent ở chế độ offline)
# --------------------------------------------------------------------------------------

def is_question(message: str) -> bool:
    """True nếu tin nhắn có ít nhất một câu hỏi / yêu cầu nhắc lại."""

    return any(_is_question(sentence) for sentence in split_sentences(message))


_FIELD_QUESTION_CUES: list[tuple[str, re.Pattern[str]]] = [
    ("name", re.compile(r"\btên\b")),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|đang ở|còn ở|sống|nơi sống)\b")),
    ("profession", re.compile(r"\b(?:nghề|làm gì|công việc)\b")),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|cách trả lời|trả lời như thế nào|trả lời ra sao)\b")),
    ("interests", re.compile(r"\b(?:quan tâm|sở thích|thích gì)\b")),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|thức uống|uống gì)\b")),
    ("favorite_food", re.compile(r"\b(?:món ăn|món gì|ăn gì)\b")),
    ("pet", re.compile(r"\b(?:nuôi|thú cưng)\b")),
]
_WHO_AM_I = re.compile(r"\b(?:là ai|về mình|mô tả)\b")


def requested_fields(question: str) -> list[str]:
    """Các field mà câu hỏi đang hỏi tới, theo thứ tự xuất hiện trong PROFILE_FIELDS."""

    lowered = normalize_text(question).casefold()
    fields = [key for key, cue in _FIELD_QUESTION_CUES if cue.search(lowered)]
    if _WHO_AM_I.search(lowered):
        for key in ("name", "profession", "interests"):
            if key not in fields:
                fields.append(key)
    return [key for key in PROFILE_FIELDS if key in fields]


def answer_from_facts(question: str, facts: dict[str, str]) -> str:
    """Câu trả lời xác định: chỉ nêu giá trị hiện tại của đúng các field được hỏi.

    Không liệt kê giá trị cũ (đã bị correction thay thế) để tránh "recall đẹp nhưng sai ý".
    """

    fields = requested_fields(question)
    if not fields:
        return "Mình chưa xác định được bạn hỏi thông tin nào; bạn nói rõ hơn giúp mình nhé."
    known = [key for key in fields if facts.get(key)]
    unknown = [key for key in fields if not facts.get(key)]
    lines = [f"- {PROFILE_FIELDS[key]}: {facts[key]}" for key in known]
    if unknown:
        lines.append("- Mình chưa có thông tin về: " + ", ".join(PROFILE_FIELDS[k].lower() for k in unknown) + ".")
    return "\n".join(lines)


def acknowledge(updates: dict[str, str]) -> str:
    """Phản hồi ngắn cho lượt không phải câu hỏi."""

    if not updates:
        return "Mình đã ghi nhận."
    return "Đã ghi nhận: " + format_facts(updates) + "."


# --------------------------------------------------------------------------------------
# Summary + compact memory
# --------------------------------------------------------------------------------------

_GIST_WORDS = 12


def _gist(content: str, max_words: int = _GIST_WORDS) -> str:
    sentences = split_sentences(content)
    first = sentences[0] if sentences else normalize_text(content)
    words = first.split()
    return " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")


def _summary_parts(messages: list[dict[str, str]], max_items: int) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "user":
            facts = merge_facts(facts, extract_profile_updates(content))
            notes.append(f"user: {_gist(content)}")
    if not notes and messages:  # chỉ có lượt assistant: vẫn giữ một dấu vết ngắn
        notes.append(f"{messages[-1].get('role', 'assistant')}: {_gist(messages[-1].get('content', ''))}")
    return facts, notes[-max_items:]


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts = []
    if facts:
        parts.append("Fact đã biết: " + format_facts(facts) + ".")
    if notes:
        parts.append("Ý chính cũ: " + " | ".join(notes))
    return "\n".join(parts)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định trích được + gist ngắn của tối đa `max_items` lượt user.

    Kích thước bị chặn (số field cố định, mỗi gist <= 12 từ) nên summary không phình theo
    độ dài lịch sử, khác với việc nối nguyên văn.
    """

    facts, notes = _summary_parts(messages, max_items)
    return _render_summary(facts, notes)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi (summary + messages) vượt `threshold_tokens` và còn message cũ hơn phần recent,
      chuyển phần cũ vào summary (gộp với fact/ghi chú của summary trước) và tăng counter.
    """

    threshold_tokens: int
    keep_messages: int
    max_summary_items: int = 6
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "facts": {}, "notes": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def _tokens(self, thread: dict[str, object]) -> int:
        total = estimate_tokens(str(thread["summary"]))
        return total + sum(estimate_tokens(m["content"]) for m in thread["messages"])  # type: ignore[index]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if len(messages) > keep and self._tokens(thread) > self.threshold_tokens:
            self._compact(thread, keep)

    def _compact(self, thread: dict[str, object], keep: int) -> None:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        cut = len(messages) - keep
        old, recent = messages[:cut], messages[cut:]
        if not old:
            return
        facts, notes = _summary_parts(old, self.max_summary_items)
        thread["facts"] = merge_facts(thread["facts"], facts)  # type: ignore[arg-type]
        thread["notes"] = (list(thread["notes"]) + notes)[-self.max_summary_items:]  # type: ignore[arg-type]
        thread["summary"] = _render_summary(thread["facts"], thread["notes"])  # type: ignore[arg-type]
        thread["messages"] = recent
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
