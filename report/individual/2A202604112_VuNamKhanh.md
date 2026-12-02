# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Vũ Nam Khánh
- MSSV: 2A202604112
- Repo: https://github.com/khanhvnm/K5-L3B-Track3-Day18-VuNamKhanh-2A202604112-MemorySystems4Agent — commit code đã chạy: 5a57dc0
- Môi trường: Python 3.15.2, pytest 8.4.2, Windows 11 (10.0.26300). Chạy offline hoàn toàn, không API key.
- Lệnh (từ root repo):

```bash
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                      # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q  # 27 passed  → lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q     # 13 passed  → lab/results/pytest-student.txt
python lab/src/benchmark.py                           # → lab/results/benchmark.txt
```

## Thiết kế CP1–CP3

**Ba lớp memory của Advanced** ([agent_advanced.py](../../lab/src/agent_advanced.py)):

| Lớp | Nơi lưu | Sống bao lâu | Vai trò |
|---|---|---|---|
| Recent messages | `CompactMemoryManager` (RAM) | trong thread | ngữ cảnh gần nhất, giữ nguyên văn `keep_messages` message |
| Summary | `CompactMemoryManager` (RAM) | trong thread | thay phần lịch sử cũ khi vượt ngưỡng |
| `User.md` | đĩa, `state/profiles/<user>/User.md` | qua phiên/instance | fact ổn định của từng user |

Mỗi lượt của Advanced (`_reply_offline`): trích fact → `upsert_facts` vào `User.md` → append user vào compact memory → đo prompt (`system + User.md + summary + recent`, user hiện tại tính đúng một lần) → sinh response → append assistant → cộng counter. Câu hỏi được trả lời **chỉ từ `User.md` đọc trên đĩa**, nên tạo instance mới vẫn nhớ và không có kho nhớ riêng trong RAM của agent.

**Estimator** (`estimate_tokens`): chuẩn hoá khoảng trắng, `ceil(len/4)`, chuỗi rỗng = 0. Dùng chung cho Baseline, Advanced, compact và benchmark.

**Định dạng hồ sơ**: markdown, mỗi fact một dòng `- Nhãn (key): giá trị`, ví dụ `- Nơi ở hiện tại (location): Huế`. `facts()` parse lại các dòng này; `upsert_facts()` sửa đúng dòng cũ bằng `edit_text` (correction thay hẳn giá trị) hoặc thêm dòng mới. Field danh sách (`response_style`, `interests`) được gộp union, giới hạn 8 mục. Header giữ tối thiểu vì `User.md` được nạp vào prompt ở mọi lượt.

**Trích fact** (`extract_profile_updates`, heuristic có cấu trúc theo `PROFILE_FIELDS`):
- Tách câu; bỏ câu hỏi (dấu `?`, cụm "là gì / ở đâu / như thế nào…", yêu cầu "nhắc lại giúp…" kể cả giữa câu).
- Câu giả định ("Nếu…") không ghi tên/nơi ở/nghề.
- Mỗi giá trị xét trong **mệnh đề** của nó (tách theo `, ; :`, "nhưng", "chứ", "còn" — trừ "không còn"):
  - phủ định/cũ ở phía trước: "không còn", "lúc đầu", "trước đây", "từ X sang Y" (X là cũ) → bỏ;
  - nhiễu: "chỉ là nơi đi họp", "công tác", "câu đùa" → bỏ;
  - lời khuyên/dự định: "nên làm", "bảo", "định chuyển" → bỏ;
  - mệnh đề sau phủ nhận ngược lại: "…, nhưng **đó** chỉ là câu đùa / chuyến công tác" → bỏ.
- Nơi ở cần cue ngay trước ("ở", "sống ở", "chuyển về", "nơi ở … là"); nghề cần cue ngay trước ("làm", "là", "nghề", "chuyển sang"). Lấy giá trị khẳng định cuối cùng trong câu.

**Compact** (`CompactMemoryManager`): sau mỗi `append`, nếu `tokens(summary) + tokens(messages) > threshold` và còn message cũ hơn phần recent → chuyển phần cũ vào summary, tăng counter. Summary = fact trích được (gộp với fact của summary trước) + tối đa 6 gist ≤ 12 từ. Kích thước bị chặn nên không phình theo độ dài thread. Counter và message tách theo thread.

**Tách user/thread**: Advanced khoá state theo `(user_id, thread_id)` nên hai user trùng tên thread không lẫn lịch sử; counter công khai tra theo `thread_id`. Baseline khoá theo `thread_id` (API counter chỉ nhận `thread_id`); benchmark đặt tên thread duy nhất.

**Bảo vệ đường dẫn** (`UserProfileStore.path_for`): ID an toàn (`[A-Za-z0-9][A-Za-z0-9_.-]*`, không có `..`) dùng trực tiếp; ID khác thành `_<slug>-<sha256[:12]>`. Tiền tố `_` không thể là ID an toàn nên hai user khác nhau không trùng file; cuối cùng kiểm tra `resolve()` nằm trong root, nếu không thì `ValueError`.

**Baseline** ([agent_baseline.py](../../lab/src/agent_baseline.py)): lịch sử theo thread trong RAM, không tạo `User.md`; prompt mỗi lượt = system + toàn bộ lịch sử thread + user hiện tại. Dùng chung bộ trích fact và `answer_from_facts` với Advanced để so sánh công bằng — khác biệt chỉ nằm ở nơi lưu memory.

## Hai bảng benchmark CP4

Nguồn: [lab/results/benchmark.txt](../../lab/results/benchmark.txt) (offline, `compact_threshold_tokens=600`, `compact_keep_messages=4`).

**Standard** — `conversations.json` (10 conversation / 101 lượt / 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2,751 | 15,687 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2,866 | 30,220 | 1.000 | 5.00 | 648 | 0 |

**Long-Context Stress** — `advanced_long_context.json` (1 conversation / 16 lượt / 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2,713 | 22,913 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2,748 | 9,967 | 1.000 | 5.00 | 371 | 11 |

**Định nghĩa chỉ số**
- *Recall*: chuẩn hoá NFC + `casefold()`; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có hoặc expected rỗng = 0; trung bình trên các câu recall.
- *Response quality* (0–5, heuristic): `3 × tỉ lệ chuỗi kỳ vọng xuất hiện + 1 (nếu ≤ 80 từ) + 1 (nếu không né tránh: "chưa có thông tin", "không biết"…)`. Đây **không** phải đánh giá ngữ nghĩa của model thật.
- *Agent tokens only*: tổng user + assistant của mọi lượt, gồm lượt recall. *Prompt tokens processed*: tổng context thực sự mang vào mỗi lượt. *Compactions*: tổng trên mọi thread của suite, gồm thread recall. *Memory growth*: tổng kích thước profile các user trong suite sau trừ trước.

**Giao thức**: mỗi suite × mỗi agent có `TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=...)`), tự xoá khi xong. Mỗi conversation dùng một training thread; ngay sau đó mỗi câu recall một thread mới. Hồ sơ giữ nguyên giữa các conversation cùng suite. Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ dùng trong hàm chấm.

**Tính lặp lại**: chạy `benchmark.py` hai lần, `cmp` hai output → giống hệt từng byte. Test `test_benchmark_is_repeatable_with_clean_state` kiểm tra lại điều này.

## Phân tích và test CP5

**Recall qua instance mới.** Baseline 0/17 câu vì mỗi câu recall ở thread mới — đúng thiết kế đối chứng. Advanced 17/17 vì câu trả lời đọc từ `User.md` trên đĩa. Correction được thể hiện đúng: ở Standard, nơi ở đổi Đà Nẵng → Huế (conv-03), nghề backend → MLOps (conv-06); câu trả lời chỉ nêu giá trị hiện tại, không liệt kê cả cũ và mới. Ở Stress, Huế → Đà Nẵng; Hà Nội ("nơi bay ra họp") và product manager ("câu đùa") không ghi đè.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 30,220 vs 15,687).** Các conversation chỉ ~10 lượt ngắn, tổng context không vượt ngưỡng 600 nên không có compact nào (Compactions = 0); trong khi `User.md` (đến ~650 bytes ≈ 160 token) được nạp vào **mọi** lượt, cả training lẫn recall. Đây là chi phí cố định của persistent memory: đổi token lấy recall.

**Compact ở thread dài (Stress: 9,967 vs 22,913, giảm ~57%).** Mỗi lượt stress dài vài trăm token; Baseline gửi lại toàn bộ lịch sử nên tổng prompt tăng bậc hai theo số lượt. Advanced compact 11 lần, giữ 4 message gần nhất + summary bị chặn (đo riêng: 1,778 token lịch sử cũ được thay bằng summary 168 token mà vẫn giữ tên, nơi ở, nghề, style). Test cá nhân cho thấy tỉ lệ Baseline/Advanced tăng theo độ dài thread (sau 10 lượt nhỏ hơn sau 40 lượt). *Agent tokens only* gần bằng nhau ở hai agent vì chỉ đếm user + assistant, không đếm lịch sử lặp lại.

**Memory growth.** 648 bytes cho 10 phiên (chủ yếu ở field danh sách `interests`/`response_style` do gộp union) và 371 bytes cho stress. File tăng chậm vì fact đơn bị thay chứ không nối thêm, nhưng field danh sách chỉ tăng (giới hạn 8 mục) và mọi byte được trả lại ở mỗi lượt prompt.

**Giới hạn đã biết.**
- Bộ trích fact là heuristic tiếng Việt viết sau khi đọc dataset → recall 1.000 đánh giá quá cao năng lực tổng quát. Câu diễn đạt lạ sẽ bị bỏ sót; mình đã thử thêm ca ngoài dataset (tên, user ID dạng email, địa danh, nghề khác) nhưng không bao phủ hết.
- `interests` có lẫn sở thích không phải kỹ thuật ("cà phê sữa đá", "chạy bộ"); `response_style` chỉ cộng dồn, nên "không cần bullet nữa" không xoá "bullet".
- Summary là gist 12 từ + fact; thông tin không thuộc `PROFILE_FIELDS` (ví dụ 4 chủ đề tin tức trong stress) chỉ còn dạng gist cụt hoặc bị đẩy ra sau 6 mục.
- Recall/quality so khớp chuỗi: câu trả lời chứa đúng chuỗi nhưng kèm fact sai vẫn được điểm; test correction của mình vì vậy kiểm tra cả chuỗi **không được** xuất hiện.
- Token là ước lượng `ceil(ký tự/4)`, không phải tokenizer hay hoá đơn API (tiếng Việt có dấu thường tốn token hơn).

**Test cá nhân** ([test_agents.py](../../lab/tests/student/test_agents.py), log [pytest-student.txt](../../lab/results/pytest-student.txt): 13 passed):
1. `test_user_markdown_read_write_edit`: đọc user chưa có → rỗng và không tạo file; ghi/đọc lại bằng instance mới; `edit_text` thay đúng một lần, không thấy → False và file không đổi; `file_size` khớp bytes UTF-8; correction qua `upsert_facts` không để lại giá trị cũ; 5 ID nguy hiểm đều nằm trong root; `a.b`, `a_b`, `a/b` khác file.
2. `test_compact_trigger`: dưới ngưỡng không compact; thread dài compact ≥ 2 lần, giữ chính xác 3 message gần nhất, summary vẫn có tên + nơi ở từ message đầu và nhỏ hơn 1/3 phần lịch sử bị thay; thread khác không bị ảnh hưởng; Advanced cũng compact.
3. `test_cross_session_recall` (hội thoại ngoài dataset): Advanced sau khi tạo instance mới nhớ tên, nơi ở mới, nghề, món ăn; **không** chứa nơi ở cũ, nơi công tác, nghề đùa; Baseline nhớ cùng thread, quên thread mới, không tạo `User.md`; hai user không lẫn fact.
4. `test_compact_reduces_prompt_load_on_long_thread`: 40 lượt dài, Advanced < Baseline, tỉ lệ > 3 và tăng theo độ dài thread.
5. Bổ sung: `test_extraction_out_of_dataset` (8 ca, gồm các lỗi đã gặp) và `test_benchmark_is_repeatable_with_clean_state`.

**Một lỗi đã tìm được và sửa.** Khi thử hội thoại ngoài dataset, câu *"Có người bảo tôi nên làm product manager, nhưng đó chỉ là câu đùa."* ghi đè nghề thành product manager. Nguyên nhân: bộ trích chỉ xét mệnh đề chứa giá trị, còn phần phủ nhận nằm ở mệnh đề sau và trỏ ngược bằng "đó"; ngoài ra "nên làm" là lời khuyên. Sửa: thêm `_HEARSAY_PREFIX` (nên/bảo/khuyên/định/sẽ…) và `_refuted_later` (mệnh đề sau dạng "đó chỉ là câu đùa / chuyến công tác"). Kiểm lại: ca này và ca "Tôi ở Vũng Tàu mấy hôm, nhưng đó chỉ là chuyến công tác" nằm trong `test_extraction_out_of_dataset`; ca đối chứng "Mình ở Huế, còn Hà Nội chỉ là nơi đi họp" vẫn giữ Huế. Các lỗi khác đã sửa trong quá trình làm: "không còn" bị tách mệnh đề sai (làm Đà Nẵng thắng Huế), regex nghề bắt chữ "m" từ đuôi "làm", "thích" trong "giải thích" bị coi là sở thích, "Đồ uống / Món ăn" viết hoa đầu câu không khớp.

## Bonus và tự đánh giá

Bonus: **không thực hiện** (B1 confidence threshold, B2 memory decay, B3 live mode đều chưa làm; `_maybe_build_langchain_agent` giữ nguyên).

| Mã | Tiêu chí | Tự chấm | Bằng chứng |
|---|---|---:|---|
| C1 | Estimator | 5/5 | `estimate_tokens`, test cp1 |
| C2 | CRUD + đường dẫn | 10/10 | `UserProfileStore`, test cp1 + test cá nhân 1 |
| C3 | Compact | 15/15 | test cp1, test cá nhân 2 & 4, Stress 11 compactions |
| C4 | Baseline | 10/10 | test cp2 |
| C5 | Persistent recall | 15/15 | test cp3, recall 1.000 |
| C6 | Correction, nhiễu, tách user | 10/10 | test cp3, test cá nhân 3 & ca ngoài dataset |
| C7 | Định nghĩa chỉ số | 10/10 | `recall_points`, `heuristic_quality`, công thức ở trên |
| C8 | Giao thức benchmark | 10/10 | test spy cp4, hai lần chạy giống hệt |
| C9 | Test cá nhân | 5/5 | 13 passed, kiểm chứng bằng gây lỗi |
| C10 | Báo cáo & bằng chứng | 10/10 | file này, `lab/results/` |
| | **Bắt buộc** | **100/100** (tự đánh giá) | |
| | **Bonus** | **0/10** | |

Phần còn yếu: heuristic trích fact phụ thuộc cách diễn đạt; câu trả lời offline là danh sách fact theo mẫu, chưa tự nhiên.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (model Claude Opus 5.5) được dùng để đọc đề, đề xuất thiết kế và hỗ trợ review code của `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, test cá nhân.
- **Tài liệu**: tài liệu trong repo đề (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `lab/src/vi_text.py`). Không dùng bài của người khác.
- **Cách tự kiểm chứng**: autograder 27/27, test cá nhân 13/13, `check_frozen` OK, benchmark chạy hai lần giống hệt, gây lỗi có chủ đích để xác nhận test bắt được hành vi sai, thử hội thoại ngoài dataset.
- **Khó khăn**: phân biệt correction với nhiễu trong tiếng Việt khi phần phủ định nằm ở mệnh đề khác giá trị; cân bằng giữa summary đủ ngắn để giảm prompt và đủ fact để không mất thông tin; giải thích vì sao Advanced tốn prompt hơn ở hội thoại ngắn.
