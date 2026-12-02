from __future__ import annotations

import json
import re
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

QUALITY_FORMULA = (
    "Response quality (0-5, heuristic, không phải đánh giá ngữ nghĩa của model): "
    "3 x (tỉ lệ chuỗi kỳ vọng xuất hiện) + 1 nếu câu trả lời <= 80 từ "
    "+ 1 nếu không né tránh ('chưa có thông tin', 'không biết', ...); trung bình trên các câu recall."
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) và kiểm tra các field cần dùng."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of conversations")
    for conv in data:
        missing = {"id", "user_id", "turns", "recall_questions"} - set(conv)
        if missing:
            raise ValueError(f"{path}: conversation {conv.get('id')!r} is missing {sorted(missing)}")
    return data


def _found_ratio(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized = _norm(answer)
    return sum(_norm(item) in normalized for item in expected) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (hoặc expected rỗng)."""

    ratio = _found_ratio(answer, expected)
    if ratio == 1.0:
        return 1.0
    return 0.5 if ratio > 0 else 0.0


_HEDGE = re.compile(r"chưa có thông tin|không biết|không rõ|chưa xác định|không nhớ")


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm 0-5 xác định, xem `QUALITY_FORMULA`.

    Giới hạn: chỉ so khớp chuỗi; không phát hiện fact sai đi kèm, không chấm độ tự nhiên.
    """

    if not (answer or "").strip():
        return 0.0
    score = 3.0 * _found_ratio(answer, expected)
    score += 1.0 if len(answer.split()) <= 80 else 0.0
    score += 0.0 if _HEDGE.search(_norm(answer)) else 1.0
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên cả suite theo giao thức thống nhất.

    - Mỗi conversation nạp vào một training thread riêng.
    - Ngay sau đó, mỗi câu recall dùng một thread mới chưa có message nào.
    - Token / prompt / compaction cộng trên mọi thread (training + recall).
    - Memory growth = tổng kích thước profile của các user trong suite sau trừ trước.
    - Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ dùng trong hàm chấm.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    qualities: list[float] = []

    for index, conv in enumerate(conversations):
        user_id = conv["user_id"]
        train_thread = f"{index:03d}-{conv['id']}-train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conv["recall_questions"]):
            recall_thread = f"{index:03d}-{conv['id']}-recall-{q_index:02d}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    growth = sum(agent.memory_file_size(user) - size_before[user] for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 2) if qualities else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
    for row in rows:
        cells = [
            row.agent_name,
            f"{row.agent_tokens_only:,}",
            f"{row.prompt_tokens_processed:,}",
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            f"{row.memory_growth_bytes:,}",
            str(row.compactions),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _dataset_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c["recall_questions"]) for c in conversations)
    return f"{len(conversations)} conversation / {turns} lượt / {recalls} câu recall"


def run_suite(config, conversations: list[dict[str, Any]]) -> list[BenchmarkRow]:
    """Mỗi suite và mỗi agent có state tạm riêng; thư mục tự xoá khi xong."""

    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress, in hai bảng so sánh."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab" / "raw-data"
    suites = (
        ("Standard benchmark", data_dir / "conversations.json"),
        ("Long-Context Stress benchmark", data_dir / "advanced_long_context.json"),
    )

    print(
        f"Mode: offline (deterministic) | compact_threshold_tokens={config.compact_threshold_tokens} "
        f"| compact_keep_messages={config.compact_keep_messages}"
    )
    for title, path in suites:
        conversations = load_conversations(path)
        rows = run_suite(config, conversations)
        print(f"\n## {title} — {path.name} ({_dataset_stats(conversations)})\n")
        print(format_rows(rows))
    print("\n" + QUALITY_FORMULA)
    print("Token = ước lượng ceil(ký tự/4) dùng chung cho mọi agent, không phải hoá đơn API.")


if __name__ == "__main__":
    main()
