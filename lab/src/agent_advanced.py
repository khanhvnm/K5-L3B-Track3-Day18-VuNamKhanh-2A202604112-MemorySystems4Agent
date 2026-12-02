from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    acknowledge,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    is_question,
)
from model_provider import build_chat_model

ADVANCED_SYSTEM_PROMPT = (
    "Bạn là trợ lý cá nhân có bộ nhớ dài hạn. Ưu tiên fact trong User.md (bản mới nhất), "
    "dùng summary và các tin nhắn gần nhất làm ngữ cảnh của phiên hiện tại."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B với ba lớp memory.

    1. Within-session: các message gần nhất của thread (trong `CompactMemoryManager`).
    2. Persistent: `User.md` riêng từng user trên đĩa → còn nguyên khi tạo instance mới.
    3. Compact: lịch sử cũ của thread dài được nén thành summary có kích thước bị chặn.

    Thread state được khoá theo (user_id, thread_id) để hai user trùng tên thread không dùng
    chung lịch sử; các counter công khai vẫn tra theo `thread_id` như interface yêu cầu.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id -> các khoá nội bộ (user_id, thread_id) đã dùng thread đó
        self._thread_keys: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, "prompt_tokens": int, "mode": str, ...}`."""

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is an optional bonus and is not wired yet.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    # ------------------------------------------------------------------

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        return f"{user_id}\x1f{thread_id}"

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(key)

        # 1-2. Trích fact ổn định và ghi vào User.md (câu hỏi/nhiễu đã bị extractor loại).
        updates = extract_profile_updates(message)
        self.profile_store.upsert_facts(user_id, updates)

        # 3. Đưa tin nhắn user vào compact memory (có thể kích hoạt compact).
        self.compact_memory.append(key, "user", message)

        # 4. Đo context thực sự mang vào lượt này.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id, message)

        # 5. Sinh câu trả lời từ memory bền vững.
        response = self._offline_response(user_id, thread_id, message, updates)

        # 6. Lưu câu trả lời và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "profile_updates": updates,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str, message: str | None = None) -> int:
        """Context của một lượt: system + User.md + summary + recent messages.

        Tin nhắn user hiện tại đã nằm trong recent sau `append`, nên được tính đúng một lần.
        Nếu nó đã bị nén ngay (keep_messages = 0) thì cộng riêng để không bỏ sót.
        """

        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        total = estimate_tokens(ADVANCED_SYSTEM_PROMPT)
        total += estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(str(ctx["summary"]))
        total += sum(estimate_tokens(m["content"]) for m in messages)
        if message is not None and not (messages and messages[-1] == {"role": "user", "content": message}):
            total += estimate_tokens(message)
        return total

    def _offline_response(
        self, user_id: str, thread_id: str, message: str, updates: dict[str, str] | None = None
    ) -> str:
        """Câu hỏi → trả lời từ fact hiện tại trong User.md; còn lại → xác nhận ngắn.

        Chỉ đọc User.md (đã cập nhật correction) nên không lộ giá trị cũ hay fact của user khác.
        """

        if is_question(message):
            return answer_from_facts(message, self.profile_store.facts(user_id))
        return acknowledge(updates if updates is not None else extract_profile_updates(message))

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
