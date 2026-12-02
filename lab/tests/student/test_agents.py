from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(config, state_dir=tmp_path / "state", compact_threshold_tokens=120, compact_keep_messages=4)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    # Chưa có file: đọc ra rỗng, kích thước 0, không tạo file khi chỉ đọc.
    assert store.read_text("khanh") == ""
    assert store.file_size("khanh") == 0
    assert not store.path_for("khanh").exists()

    # Ghi rồi đọc lại bằng instance mới (dữ liệu nằm trên đĩa, không phải RAM).
    path = store.write_text("khanh", "# User.md\n\n- Nơi ở: Huế\n- Ghi chú: Huế mưa nhiều\n")
    assert path.exists() and path.name == "User.md"
    assert UserProfileStore(tmp_path / "profiles").read_text("khanh").count("Huế") == 2

    # edit_text thay đúng MỘT lần xuất hiện; không thấy thì False và không đổi file.
    assert store.edit_text("khanh", "Huế", "Đà Lạt") is True
    assert store.read_text("khanh") == "# User.md\n\n- Nơi ở: Đà Lạt\n- Ghi chú: Huế mưa nhiều\n"
    before = store.read_text("khanh")
    assert store.edit_text("khanh", "Sài Gòn", "x") is False
    assert store.read_text("khanh") == before
    assert store.file_size("khanh") == len(before.encode("utf-8"))

    # upsert_facts: correction sửa đúng dòng cũ, không để lại giá trị cũ.
    other = UserProfileStore(tmp_path / "profiles2")
    other.upsert_facts("an", {"location": "Đà Nẵng", "profession": "backend engineer"})
    other.upsert_facts("an", {"location": "Huế"})
    text = other.read_text("an")
    assert "Huế" in text and "Đà Nẵng" not in text
    assert text.count("(location)") == 1
    assert other.facts("an") == {"location": "Huế", "profession": "backend engineer"}

    # Không lẫn user, không thoát khỏi thư mục profile, ID khác nhau không trùng file.
    assert other.read_text("binh") == ""
    root = (tmp_path / "profiles").resolve()
    for user in ("../../evil", "..\\evil", "C:/evil", "/etc/passwd", "a/b"):
        assert store.path_for(user).resolve().is_relative_to(root)
    assert store.path_for("a.b") != store.path_for("a_b") != store.path_for("a/b")


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=100, keep_messages=3)

    # Dưới ngưỡng: không compact.
    for text in ("ngắn một", "ngắn hai", "ngắn ba", "ngắn bốn"):
        manager.append("short", "user", text)
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["summary"] == ""
    assert len(manager.context("short")["messages"]) == 4

    # Thread dài: fact đầu tiên phải sống sót qua nhiều lần compact.
    manager.append("long", "user", "Mình tên là Vũ Nam Khánh. Mình đang sống ở Hải Phòng.")
    filler = [("Nội dung kỹ thuật dài về pipeline dữ liệu và kiểm thử. " * 8) + str(i) for i in range(15)]
    for text in filler:
        manager.append("long", "user", text)
    ctx = manager.context("long")

    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    # Giữ chính xác 3 message gần nhất.
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-3:]]
    # Summary giữ fact cũ và ngắn hơn nhiều so với phần lịch sử bị thay thế.
    summary = norm(ctx["summary"])
    assert "vũ nam khánh" in summary and "hải phòng" in summary
    replaced = estimate_tokens("Mình tên là Vũ Nam Khánh.") + sum(estimate_tokens(t) for t in filler[:-3])
    assert estimate_tokens(ctx["summary"]) < replaced / 3

    # Thread khác không dùng chung counter/message.
    assert manager.compaction_count("short") == 0

    # Ở mức agent: thread dài trong Advanced cũng compact.
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    for text in filler:
        agent.reply("reader", "agent-long", text)
    assert agent.compaction_count("agent-long") > 0
    assert agent.compaction_count("never-used") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    learn = [
        "Chào bạn, mình tên là Vũ Nam Khánh.",
        "Mình đang sống ở Hải Phòng và làm data engineer.",
        "Món ăn yêu thích của mình là bún chả.",
        "Mình không còn ở Hải Phòng nữa, giờ chuyển ra sống ở Hà Nội.",
        "Đà Lạt chỉ là nơi mình đi công tác tuần trước.",
        "Có người bảo mình nên làm product manager, nhưng đó chỉ là câu đùa.",
        "Mình có sống ở Đà Lạt không?",
    ]
    question = "Nhắc lại giúp mình: tên, nơi ở hiện tại, nghề nghiệp và món ăn yêu thích."

    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    for text in learn:
        advanced.reply("khanh", "session-1", text)
        baseline.reply("khanh", "session-1", text)

    # Tạo instance mới (mất toàn bộ RAM) rồi hỏi ở thread mới.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("khanh", "session-2", question)["response"])
    for fact in ("vũ nam khánh", "hà nội", "data engineer", "bún chả"):
        assert fact in answer
    # Correction và nhiễu: giá trị cũ / nhiễu không được xuất hiện.
    for wrong in ("hải phòng", "đà lạt", "product manager"):
        assert wrong not in answer

    # Baseline: thread cũ còn nhớ, thread mới quên, không tạo User.md.
    assert "vũ nam khánh" in norm(baseline.reply("khanh", "session-1", "Mình tên gì?")["response"])
    fresh = norm(baseline.reply("khanh", "session-2", question)["response"])
    assert "vũ nam khánh" not in fresh and "hà nội" not in fresh
    assert baseline.memory_file_size("khanh") == 0
    assert len(list(config.state_dir.rglob("User.md"))) == 1  # chỉ hồ sơ của Advanced

    # Tách user: người khác không thấy fact của khanh.
    restarted.reply("lan", "lan-1", "Mình tên là Lan. Mình ở Cần Thơ.")
    other = norm(restarted.reply("lan", "lan-2", "Mình tên gì và ở đâu?")["response"])
    assert "lan" in other and "cần thơ" in other
    assert "khánh" not in other and "hà nội" not in other


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    checkpoints = {}
    for idx in range(40):
        text = ("Ghi chú dài về triển khai mô hình, giám sát và chi phí suy luận. " * 6) + str(idx)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)
        if idx in (9, 39):
            checkpoints[idx] = (baseline.prompt_token_usage("long"), advanced.prompt_token_usage("long"))

    assert advanced.compaction_count("long") > 0
    base_10, adv_10 = checkpoints[9]
    base_40, adv_40 = checkpoints[39]
    assert 0 < adv_40 < base_40
    # Baseline tăng bậc hai, Advanced gần tuyến tính → khoảng cách nới rộng theo độ dài thread.
    assert base_40 / adv_40 > base_10 / adv_10
    assert base_40 / adv_40 > 3
    # Agent tokens (user + assistant) không gồm lịch sử lặp lại nên hai agent cùng bậc.
    assert advanced.token_usage("long") < 2 * baseline.token_usage("long")


@pytest.mark.parametrize(
    "message,expected,forbidden",
    [
        ("Tôi là Minh Thư, đang làm data scientist.", {"name": "Minh Thư", "profession": "data scientist"}, set()),
        ("Mình là MLOps engineer.", {"profession": "MLOps engineer"}, {"name"}),
        ("Mình ở Huế, còn Hà Nội chỉ là nơi đi họp.", {"location": "Huế"}, set()),
        ("Mình định chuyển về Đà Lạt năm sau.", {}, {"location"}),
        ("Tôi ở Vũng Tàu mấy hôm, nhưng đó chỉ là chuyến công tác.", {}, {"location"}),
        ("Đồ uống yêu thích của mình là trà đào.", {"favorite_drink": "trà đào"}, set()),
        ("Sang phiên mới, nhắc lại giúp mình tên và nơi ở.", {}, {"name", "location"}),
        ("Mình nghĩ đây là phần sinh viên học được nhiều nhất.", {}, {"profession"}),
    ],
)
def test_extraction_out_of_dataset(message: str, expected: dict[str, str], forbidden: set[str]) -> None:
    """Ca ngoài dataset, gồm các lỗi đã tìm thấy khi phát triển (hearsay, back-reference, request)."""

    facts = extract_profile_updates(message)
    for key, value in expected.items():
        assert facts.get(key) == value
    assert not (forbidden & facts.keys())


def test_benchmark_is_repeatable_with_clean_state(tmp_path: Path) -> None:
    import benchmark

    root = Path(__file__).resolve().parents[3]
    conversations = benchmark.load_conversations(root / "lab/raw-data/advanced_long_context.json")
    config = load_config(tmp_path)
    first = benchmark.run_suite(config, conversations)
    second = benchmark.run_suite(config, conversations)
    assert first == second
    baseline, advanced = first
    assert baseline.memory_growth_bytes == 0 and baseline.compactions == 0
    assert advanced.recall_score > baseline.recall_score
    assert advanced.prompt_tokens_processed < baseline.prompt_tokens_processed
