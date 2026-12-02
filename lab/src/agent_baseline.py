from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import acknowledge, answer_from_facts, estimate_tokens, extract_profile_updates, is_question, merge_facts
from model_provider import build_chat_model

BASELINE_SYSTEM_PROMPT = (
    "Bạn là trợ lý cá nhân. Chỉ dùng lịch sử của cuộc trò chuyện hiện tại; "
    "không có bộ nhớ dài hạn giữa các phiên."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    # Fact suy ra từ chính các tin nhắn của thread này (chỉ trong RAM, mất khi sang thread mới).
    facts: dict[str, str] = field(default_factory=dict)


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Mỗi `thread_id` có lịch sử riêng trong RAM; không đọc/ghi `User.md`.
    - `user_id` không được dùng để nối lịch sử giữa các thread, nên thread mới luôn "quên".
    - Mỗi lượt gửi lại toàn bộ lịch sử thread làm prompt → prompt load tăng tuyến tính theo
      độ dài thread (tổng tăng bậc hai). Đây là đối chứng cho Advanced.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, "prompt_tokens": int, "mode": str}`.

        Live mode là bonus và chưa bật, nên mọi lượt đi đường offline xác định.
        """

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is an optional bonus and is not wired yet.")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _prompt_tokens(self, session: SessionState, message: str) -> int:
        """Context của một lượt: system + toàn bộ lịch sử thread + user hiện tại (đúng một lần)."""

        history = sum(estimate_tokens(m["content"]) for m in session.messages)
        return estimate_tokens(BASELINE_SYSTEM_PROMPT) + history + estimate_tokens(message)

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())

        prompt_tokens = self._prompt_tokens(session, message)

        updates = extract_profile_updates(message)
        session.facts = merge_facts(session.facts, updates)
        if is_question(message):
            response = answer_from_facts(message, session.facts)
        else:
            response = acknowledge(updates)

        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
