# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## 1. Thông tin và cách tái hiện

- **Họ và tên:** Lý Thanh Lâm
- **MSSV:** `2A202603475`
- **Link repo:** `https://github.com/LysLama/K5-L3A-Track3-Day18-LyThanhLam-2A202603475-MemorySystems4Agent`
- **Commit code đã chạy:** Sẽ chốt ở commit nộp bài trên nhánh `main` (base trước khi hoàn thiện: `fab9df1`; mọi log trong `lab/results/` được sinh trực tiếp từ trạng thái code cuối cùng sau khi vượt qua `check_frozen.py` và 55/55 test).
- **Môi trường thực tế:**
  - Hệ điều hành: Windows 11 (PowerShell)
  - Python: `3.13.14` (core offline); thư viện core theo `lab/config/requirements.txt` (`pytest==8.4.2`, `tabulate`, `python-dotenv`).
  - Môi trường live (Bonus B3, cài tách riêng ngoài repo ở thư mục tạm): `langchain==1.5.2`, `langgraph==1.2.25`, `langchain-openai==1.8.5`.
- **Lệnh cài đặt và chạy lại phần bắt buộc (100% offline, không cần API key):**

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
python lab/tools/test_lab.py -q
```

---

## 2. Thiết kế CP1–CP3

Hệ thống tách bạch **ba lớp bộ nhớ độc lập** với vai trò rõ ràng thay vì gộp chung trên RAM:

1. **Short-term / Within-session memory (`BaselineAgent.sessions` và `CompactMemoryManager`):** lưu các tin nhắn gần nhất theo từng thread. Baseline chỉ có lớp này nên nhớ được trong cùng thread nhưng hoàn toàn quên khi mở thread mới.
2. **Persistent long-term memory (`UserProfileStore` -> `state/profiles/<user>/User.md`):** lưu các fact ổn định về người dùng dưới dạng Markdown trên đĩa. Khi khởi tạo lại `AdvancedAgent` mới trên cùng `state_dir`, agent đọc lại trực tiếp từ `User.md` nên giữ được trí nhớ qua phiên/restart.
3. **Compact memory (`CompactMemoryManager` + `summarize_messages`):** tự động nén phần lịch sử cũ thành bản tóm tắt có giới hạn độ dài khi tổng token của thread vượt `threshold_tokens`, đồng thời giữ nguyên vẹn `keep_messages` tin nhắn gần nhất.

### Các thành phần đã triển khai

- **Token estimator dùng chung (`lab/src/memory_store.py::estimate_tokens`):**
  - Chuẩn hóa chuỗi bằng `vi_text.normalize_text`, trả về `0` cho chuỗi rỗng/chỉ chứa khoảng trắng, và `max(1, math.ceil(len(cleaned) / 4))` cho văn bản có nội dung.
  - Được dùng thống nhất ở `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` để mọi phép so sánh token đều cùng thang đo.
- **Lưu trữ hồ sơ và bảo vệ đường dẫn (`lab/src/memory_store.py::UserProfileStore`):**
  - `path_for(user_id)` từ chối mọi `user_id` rỗng hoặc chứa ký tự nguy hiểm (`..`, `/`, `\`, `:`, `\x00`) bằng `ValueError`, kiểm tra `candidate.resolve().is_relative_to(root_dir.resolve())` để chặn path traversal. Với `user_id` hợp lệ có dấu/ký tự đặc biệt, tự động gắn hậu tố hash SHA-256 8 ký tự để đảm bảo hai user khác nhau không bao giờ đụng chung một file.
  - `write_text` ghi UTF-8 với `newline="\n"` để kích thước byte (`file_size`) ổn định giữa Windows và Linux. `edit_text` thay đúng lần xuất hiện đầu tiên (`str.replace(..., 1)`) và trả `False` nếu không tìm thấy chuỗi.
  - Định dạng `User.md` theo chuẩn Markdown dễ đọc cho người và dễ parse lại cho máy:

    ```markdown
    # User Profile (<user_id>)

    - **Tên (`name`)**: ...
    - **Nơi ở hiện tại (`location`)**: ...
    - **Nghề nghiệp hiện tại (`profession`)**: ...
    ```

- **Trích xuất fact, xử lý đính chính và lọc nhiễu (`extract_profile_candidates`, `extract_profile_updates`):**
  - Tách câu bằng `vi_text.split_sentences`, loại bỏ hoàn toàn câu hỏi (dấu `?`, cụm hỏi như `phải không`, `ở đâu`, `tên gì`, `có biết ... không`, `nhắc lại giúp`).
  - **Tách mệnh đề khi xử lý correction và nhiễu:** với `location` và `profession`, câu được tách theo dấu phẩy/liên từ (`nhưng`, `chứ`, `còn`, `dù`). Mọi địa danh/nghề đi kèm ngữ cảnh phủ định hoặc nhiễu (`đi họp`, `công tác`, `chỉ là nơi`, `không còn ở`, `chỉ là câu đùa`, `đùa với`, `ví dụ cũ`, `đừng nói ... nữa`) được đưa vào tập loại trừ (`negated_locations` / `negated_roles`) và không bao giờ ghi đè fact thật.
  - Khi có đính chính (`không còn ở X, giờ chuyển sang Y`, `từ X sang Y`, `không còn làm X nữa, giờ chuyển sang Y`), `UserProfileStore.upsert_facts` ghi đè thẳng trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) nên giá trị cũ bị xóa hoàn toàn khỏi `User.md`. Các trường đa trị (`interests`, `response_style`) được hợp nhất không trùng lặp (`_merge_multi_value`).
- **Compact memory bảo toàn fact qua nhiều lần nén (`CompactMemoryManager`, `summarize_messages`, `_merge_summaries`):**
  - Kích hoạt chỉ khi `estimate_tokens(summary) + sum(estimate_tokens(m)) > threshold_tokens` và `len(messages) > keep_messages`.
  - Bản tóm tắt gồm 2 phần: dòng `Facts: ...` ghim các fact ổn định đã trích xuất (được kế thừa và cập nhật qua mọi lần nén lặp lại) và tối đa 4 gạch đầu dòng rút gọn (`<= 84` ký tự/mục) cho ngữ cảnh gần đây. Nhờ vậy dung lượng summary bị chặn trên, không phình tuyến tính khi thread kéo dài 20–40 lượt.
- **Hai agent và cô lập user/thread (`lab/src/agent_baseline.py`, `lab/src/agent_advanced.py`):**
  - `BaselineAgent` giữ `SessionState` trong RAM theo `thread_id`, không tạo `User.md`, trả lời được trong cùng thread và tự động quên ở thread mới.
  - `AdvancedAgent` thực hiện đúng luồng: `extract_profile_updates` -> `upsert_facts` -> `compact_memory.append(user)` -> `_estimate_prompt_context_tokens` (tính `User.md` + `summary` + `recent messages`, trong đó tin nhắn user hiện tại được tính đúng một lần) -> `_offline_response` (đọc trực tiếp từ `User.md` trên đĩa) -> `compact_memory.append(assistant)` -> cập nhật counter.
  - Để tránh va chạm khi hai user dùng chung tên `thread_id` (ví dụ cùng dùng `"shared-room"`), `AdvancedAgent` nội bộ hóa khóa compact theo `f"{user_id}::{thread_id}"`, vừa cô lập tuyệt đối lịch sử giữa hai user vừa tổng hợp chính xác `compaction_count(thread_id)`.

---

## 3. Hai bảng benchmark CP4

Kết quả dưới đây được trích nguyên văn từ chạy thật `python lab/src/benchmark.py` (lưu tại `lab/results/benchmark.txt`):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              3389 |                   14470 |                 0.00 |             1.50 |                     0 |           0 |
| Advanced |              3497 |                   29223 |                 1.00 |             5.00 |                   684 |           0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              2793 |                   22454 |                 0.00 |             1.50 |                     0 |           0 |
| Advanced |              2927 |                    9032 |                 1.00 |             5.00 |                   450 |          12 |

### Hợp đồng phép đo, công thức quality và tính lặp lại

- **Chuẩn hóa Cross-session recall (`benchmark.py::recall_points`):** Chuẩn hóa cả câu trả lời và từng chuỗi trong `expected_contains` bằng Unicode `NFC` + `.casefold()`. Khớp đủ toàn bộ = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`. `expected_contains` chỉ đi vào hàm chấm, tuyệt đối không truyền vào agent.
- **Công thức Response quality heuristic trong `[0.0, 5.0]` (`benchmark.py::heuristic_quality`):**
  - Chuỗi rỗng -> `0.0`.
  - Điểm tổng = $\min(5.0,\; S_{\text{coverage}} + S_{\text{substance}} + S_{\text{conciseness}})$, trong đó:
    1. **Độ phủ sự kiện ($S_{\text{coverage}} \in [0, 3.0]$):** $3.0 \times \frac{\text{số chuỗi expected khớp}}{|\text{expected}|}$.
    2. **Tính thực chất / trung thực ($S_{\text{substance}} \in [0, 1.0]$):** `0.5` nếu câu trả lời thừa nhận không có thông tin (`"không có thông tin"`, `"không biết"`, ...) hoặc quá ngắn (`< 15` ký tự); `1.0` nếu cung cấp thông tin thực tế (`>= 15` ký tự).
    3. **Độ súc tích ($S_{\text{conciseness}} \in [0, 1.0]$):** `1.0` khi độ dài trong `20–500` ký tự; `0.6` khi trong `8–19` hoặc `501–900` ký tự; `0.3` nếu quá cụt hoặc quá lan man.
  - **Giới hạn:** Đây là heuristic offline dựa trên đối chiếu chuỗi và độ dài, **không phải** đánh giá ngữ nghĩa hay độ tự nhiên bằng LLM thật (LLM-as-a-Judge).
- **Phạm vi cộng chỉ số và trạng thái sạch:** `run_agent_benchmark` chạy tuần tự từng conversation trên `train_thread` riêng, hỏi ngay từng câu recall trên một `recall_thread` mới hoàn toàn, và cộng `token_usage`, `prompt_token_usage`, `compaction_count` trên **tất cả** training + recall threads. Mỗi suite chạy trong `tempfile.TemporaryDirectory()` kết hợp `dataclasses.replace(config, state_dir=...)` để khởi đầu sạch và tự dọn sau khi xong.
- **Đối chiếu 2 lần chạy liên tiếp:** Chạy `python lab/src/benchmark.py` hai lần độc lập cho output giống nhau từng ký tự (`Run1 == Run2: True`), xác nhận tính tất định 100% ở chế độ offline.

---

## 4. Phân tích và test CP5

### Phân tích hành vi và trade-off

1. **Cross-session recall qua instance restart:**
   - Baseline đạt `0.00` recall trên cả hai suite vì mỗi câu recall mở một thread mới không có lịch sử (dù Baseline vẫn nhớ đúng khi hỏi lại trong cùng thread).
   - Advanced đạt `1.00` recall trên cả 14 câu Standard và 3 câu Stress nhờ đọc trực tiếp từ `User.md` bền vững trên đĩa sau khi tạo instance mới, đồng thời cập nhật đúng 2 lần correction quan trọng (`Đà Nẵng -> Huế`, `backend engineer -> MLOps engineer` ở Standard; `Huế -> Đà Nẵng` và bác bỏ nhiễu `Hà Nội` / `product manager` ở Stress).
2. **Tại sao Advanced tốn prompt tokens hơn ở hội thoại ngắn (Standard)?**
   - Trên Standard (10 hội thoại ngắn, mỗi hội thoại 10–11 lượt ngắn), không thread nào vượt ngưỡng `600` token nên `Compactions = 0`.
   - Trong khi đó, `Advanced` phải chèn `User.md` (tăng dần tới `684` bytes $\approx 170$ tokens) vào prompt của cả 115 lượt (101 training + 14 recall). Do đó tổng `Prompt tokens processed` tăng từ `14,470` lên `29,223` (**+102.0%**). Đây là cái giá tất yếu của persistent memory injection khi ngữ cảnh hội thoại còn ngắn.
3. **Compact memory đảo chiều chi phí ở hội thoại dài (Stress):**
   - Trên Stress (16 lượt rất dài, nhiều tin tức NASA/X-59/WMO/BC Energy), lịch sử của Baseline phình bậc hai $O(N^2)$ vì phải nạp lại toàn bộ tin nhắn cũ ở mỗi lượt -> `22,454` prompt tokens.
   - `Advanced` kích hoạt **12 lần compaction**, giữ lại đúng 4 tin nhắn gần nhất + bản summary gọn có chặn trên + `User.md` (`450` bytes), kéo `Prompt tokens processed` xuống còn `9,032` — **giảm 59.8%** so với Baseline trong khi vẫn đạt `1.00` recall.
4. **Memory growth, rủi ro giữ sai fact và giới hạn của mô phỏng offline:**
   - `User.md` tăng từ `0` lên `684` bytes (Standard) và `450` bytes (Stress). Dù nhỏ trong lab 10 phiên, ở hệ thống chạy nhiều tháng nếu không lọc trùng/không giới hạn trường đa trị (`interests`, `response_style`) hoặc không có cơ chế decay, hồ sơ sẽ phình to và làm tăng chi phí prompt cố định ở mọi lượt.
   - **Rủi ro giữ sai fact / mất thông tin khi nén:** Nếu bộ trích xuất hiểu nhầm một câu kể chuyện hay câu đùa thành khẳng định, `User.md` sẽ bị nhiễm độc và phát tán sai lệch sang mọi phiên sau. Ngược lại, khi `CompactMemoryManager` cắt ngắn các tin nhắn cũ xuống 4 gạch đầu dòng, các chi tiết số liệu tinh vi (như độ cao `29,500 feet` của X-59 hay xác suất `80%` của WMO) sẽ bị mất khỏi summary nếu không được ghim.
   - **Giới hạn so khớp chuỗi:** `recall_points` chỉ kiểm tra chuỗi kỳ vọng có xuất hiện hay không; một câu trả lời liệt kê cả `"Đà Nẵng"` lẫn `"Huế"` vẫn có thể đạt `1.0` recall nếu không có kiểm tra phủ định (như trong autograder `test_correction_questions_and_noise` và test cá nhân ngoài dataset).

### Kiểm chứng bằng test cá nhân và lỗi thực tế đã sửa

Toàn bộ log test chạy thật được lưu ở `lab/results/pytest-core.txt` (**27/27 passed**) và `lab/results/pytest-student.txt` (**8/8 passed**), cùng tổng toàn bộ repo `python lab/tools/test_lab.py -q` (**55/55 passed**, `FROZEN OK: 39/39`).

- **4 test cá nhân bắt buộc (`lab/tests/student/test_agents.py`):**
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo, đọc, ghi, sửa đúng 1 lần xuất hiện (`edit_text`), xử lý chuỗi không tồn tại, cô lập 2 user `thao_vy`/`quoc_bao`, và chặn path traversal `../../etc/passwd`.
  2. `test_compact_trigger`: đẩy 10 lượt dài vào `CompactMemoryManager`, kiểm tra `compaction_count >= 2`, giữ nguyên 2 tin nhắn cuối, bảo toàn fact `"Thảo Vy"`/`"Cần Thơ"` trong summary, và thread độc lập có `0` compaction.
  3. `test_cross_session_recall`: dùng dữ liệu ngoài dataset (`thao_vy`, `Quy Nhơn`, `data engineer`, `trà đào`, `mèo Anh tên Miu`), chứng minh Baseline nhớ trong cùng thread nhưng quên ở thread mới, còn Advanced nhớ đủ sau khi khởi tạo lại instance mới.
  4. `test_compact_reduces_prompt_load_on_long_thread`: so sánh 28 lượt dài giữa Baseline và Advanced, khẳng định `compaction_count > 0` và mức giảm prompt token `> 35%`.
- **4 test mở rộng ngoài dataset và kiểm chứng Bonus:**
  5. `test_out_of_dataset_correction_noise_and_shared_thread_isolation`: hai user `user_x` và `user_y` dùng chung tên `thread_id="shared-room"`, thử correction (`Cần Thơ -> Đà Lạt`), nhiễu công tác (`Tokyo`), câu đùa (`Designer`) và câu hỏi bẫy (`Mình còn ở Cần Thơ phải không?`).
  6. `test_bonus_b1_confidence_threshold_filters_hedged_facts`: đối chứng trực tiếp `confidence_threshold=0.7` vs `0.4` trên câu suy đoán/lưỡng lự.
  7. `test_bonus_b2_controlled_memory_decay_and_forgetting_risk`: kiểm tra decay xác định theo mốc thời gian `t0 -> t0 + 90d`, minh họa fact được ôn lại/ghim sống sót còn fact không ghim bị quên.
  8. `test_bonus_b3_live_path_uses_provider_usage_and_syncs_profile`: kiểm tra luồng `_reply_live` với stub cục bộ (không gọi mạng) đọc `usage_metadata.input_tokens` và đồng bộ `User.md`.

- **Các lỗi thực tế phát hiện và đã khắc phục trong quá trình kiểm chứng:**
  1. **Lỗi thiếu trigger nhận diện câu hỏi nơi ở (`"nơi mình đang sống"`):** Khi chạy `cp3`, `test_advanced_recalls_after_instance_restart` fail vì câu hỏi `"Tên mình và nơi mình đang sống là gì?"` không khớp regex ban đầu vốn chỉ tìm `nơi ở|sống ở`. **Cách sửa:** mở rộng `_RECALL_FIELD_TRIGGERS["location"]` trong `agent_baseline.py` và `agent_advanced.py` để phủ cụm `đang sống|nơi \w+ (?:đang )?sống|chỗ ở`. **Bằng chứng:** `cp3` chuyển từ `7/8` sang `8/8 passed`.
  2. **Lỗi tiếng Việt `"giải thích"` khớp nhầm động từ `"thích"` và `"nghề nghiệp mới"` khớp nhầm `"nghề <role>"`:** Khi kiểm tra trực tiếp `User.md` trên Standard benchmark, phát hiện `interests` chứa nhầm `"bạn thử nêu thêm một ví dụ số liệu minh họa"` (từ `"giải thích"`) và `profession` bị ghi đè thành `"nghiệp mới"` khiến Standard recall chỉ đạt `0.89`. **Cách sửa:** dùng negative lookbehind `(?<!giải\s)\bthích\b` cho `_extract_interests`, chặn tiền tố `nghiệp|mới|cũ|hiện` trong `_NON_PROFESSION_PREFIXES` và yêu cầu dấu câu/đầu câu trước `nghề (?!nghiệp\b)`. **Bằng chứng:** Standard recall tăng từ `0.89` lên `1.00`, `User.md` sạch hoàn toàn.
  3. **Lỗi CRLF trên Windows làm sai lệch kích thước file (`104` vs `101` bytes):** Khi chạy `test_user_markdown_read_write_edit`, `Path.write_text` mặc định chuyển `\n` thành `\r\n` trên Windows khiến `file_size()` lớn hơn `len(content.encode("utf-8"))` đúng 3 bytes (3 dòng). **Cách sửa:** truyền `newline="\n"` trong `UserProfileStore.write_text`. **Bằng chứng:** `test_user_markdown_read_write_edit` pass và byte size `User.md` nhất quán trên mọi hệ điều hành.
  4. **Lỗi tương thích tool-calling HTTP 400 ở Live mode với OpenAI-compatible endpoint:** Khi thử Bonus B3 với Cloudflare Workers AI (`@cf/meta/llama-3.3-70b-instruct-fp8-fast`), `BaselineAgent` chạy thành công nhưng `AdvancedAgent` nhận HTTP 400 do endpoint từ chối JSON schema của LangChain `bind_tools`. **Cách sửa:** bổ sung cơ chế fallback tự động trong `AdvancedAgent._reply_live` sang `create_agent(..., tools=[])` (vẫn giữ `InMemorySaver`, `SummarizationMiddleware` và inject `User.md`). **Bằng chứng:** thực nghiệm live hoàn tất ở `lab/results/bonus-live-comparison.txt`.

---

## 5. Bonus và tự đánh giá

Tất cả phần Bonus được tách riêng khỏi 100 điểm core; phần core chạy 100% offline không cần cài SDK live hay API key.

### B1 — Confidence threshold có tác dụng (+3 điểm)

- **Triển khai:** `extract_profile_candidates()` gán điểm tin cậy (`0.97` cho đính chính rõ ràng, `0.92` cho khẳng định tường minh, `0.45` cho câu suy đoán/lưỡng lự có từ khóa `có lẽ`, `hình như`, `đang cân nhắc`, `chắc là`, ...). `AdvancedAgent` truyền `self.config.confidence_threshold` vào `extract_profile_updates()`.
- **Đối chứng trước/sau (trích từ `lab/results/bonus-b1-b2.txt`):**

| Threshold | Persisted location | Persisted drink | User.md bytes | Cross-session recall answer |
|----------:|--------------------|-----------------|--------------:|-----------------------------|
|      0.40 | Vũng Tàu           | trà xanh        |           135 | Theo hồ sơ hiện tại của bạn, Nơi ở hiện tại: Vũng Tàu; Đồ uống yêu thích: trà xanh. |
|      0.70 | Quy Nhơn           | cà phê đen      |           138 | Theo hồ sơ hiện tại của bạn, Nơi ở hiện tại: Quy Nhơn; Đồ uống yêu thích: cà phê đen. |

- **Nhận xét:** Ở ngưỡng thấp (`0.40`), câu lưỡng lự (`"Có lẽ mình đang cân nhắc chuyển sang sống ở Vũng Tàu"`) ghi đè sai fact đã xác nhận (`Quy Nhơn`). Ở ngưỡng mặc định (`0.70`), candidate tin cậy `0.45` bị chặn sạch trong khi đính chính rõ ràng (`0.97`) vẫn cập nhật bình thường.

### B2 — Memory decay có kiểm soát (+3 điểm)

- **Triển khai:** `compute_retention_score` và `UserProfileStore.apply_memory_decay` (opt-in) dùng mô hình suy giảm theo hàm mũ kết hợp tần suất truy cập:
  $$R(t) = \min\!\Big(1.0,\; c \cdot 2^{-\Delta t / H} \cdot \big(1 + \alpha \ln(1 + n_{\text{access}})\big)\Big)$$
  với bán rã $H = 30$ ngày, $\alpha = 0.25$, ngưỡng giữ `min_retention = 0.25`, và hỗ trợ `pinned_keys` cho các fact cốt lõi không được quên.
- **Kết quả mô phỏng xác định theo thời gian (trích từ `lab/results/bonus-b1-b2.txt`, `name` được pin, `location` được ôn lại ở Ngày 20 & Ngày 50, `pet` không được nhắc lại):**

| Timeline | Retained | Decayed | Decayed Fields | Scores (`name / loc / pet`) | User.md bytes |
|----------|---------:|--------:|----------------|-----------------------------|--------------:|
| Day 0    |        5 |       0 | -              | `0.92 / 1.00 / 1.00`        | `288 -> 288`  |
| Day 30   |        5 |       0 | -              | `0.92 / 0.93 / 0.54`        | `288 -> 288`  |
| Day 60   |        5 |       0 | -              | `0.92 / 0.98 / 0.27`        | `288 -> 288`  |
| Day 90   |        2 |       3 | `favorite_drink, pet, profession` | `0.92 / 0.49 / 0.13` | `288 -> 110` |
| Day 120  |        1 |       4 | `favorite_drink, location, pet, profession` | `0.92 / 0.25 / 0.07` | `288 -> 62` |

- **Tác động recall và nguy cơ quên fact còn đúng:** Decay giúp giảm **61.8%** kích thước hồ sơ ở Ngày 90 (`288 -> 110` bytes), chống phình `User.md` và loại bỏ sở thích tạm thời đã lỗi thời. Tuy nhiên bảng trên cũng phơi bày **nguy cơ thực tế**: các fact vẫn đúng nhưng ít được nhắc lại (như `pet: corgi tên Bơ` hoặc dị ứng/y tế trong ứng dụng thật) sẽ bị xóa ở Ngày 90 nếu không có phân loại `pinned` (hoặc chuyển sang kho lưu trữ lạnh `Archive.md` thay vì xóa hẳn).

### B3 — Live mode (+4 điểm)

- **Triển khai:** Cả `BaselineAgent._maybe_build_langchain_agent` và `AdvancedAgent._maybe_build_langchain_agent` sử dụng lazy import `langchain.agents.create_agent`, `langgraph.checkpoint.memory.InMemorySaver`, `SummarizationMiddleware` và `build_chat_model(self.config.model)` từ `model_provider.py`, đọc số token thật qua `input_tokens_from_usage()`.
- **Đối chứng Offline vs Live trên cùng kịch bản 2 phiên có correction + noise (trích từ `lab/results/bonus-live-comparison.txt`, đã loại bỏ hoàn toàn API key và account ID; model `@cf/meta/llama-3.3-70b-instruct-fp8-fast` qua OpenAI-compatible endpoint):**

| Agent (Mode)       | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions | Wall time |
|--------------------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|----------:|
| Baseline (Offline) |               233 |                     248 |                 0.00 |             1.50 |                     0 |           0 |     0.00s |
| Advanced (Offline) |               237 |                     720 |                 1.00 |             5.00 |                   324 |           0 |     0.03s |
| Baseline (Live)    |               308 |                    1082 |                 0.00 |             1.50 |                     0 |           0 |    11.52s |
| Advanced (Live)    |               227 |                    2318 |                 1.00 |             5.00 |                   324 |           0 |     7.72s |

- **So sánh Offline vs Live, chi phí và rủi ro:**
  - Về hành vi nhớ qua phiên, Live mode xác nhận kết quả giống Offline: `Baseline (Live)` trả lời *"Tôi không có thông tin về vị trí và nghề nghiệp của bạn vì tôi không lưu bộ nhớ qua phiên"*, còn `Advanced (Live)` trả lời tự nhiên và chính xác *"Mình đang ở Huế và làm nghề MLOps engineer."* (không bị nhiễu bởi `Đà Nẵng`, `Hà Nội` hay `product manager`).
  - **Chênh lệch token thật vs ước lượng:** `Prompt tokens processed` ở Live cao gấp **3.2–4.4 lần** Offline (`2,318` vs `720` cho Advanced) vì bao gồm system prompt, chat template tokens và đặc thù tokenizer BPE tách tiếng Việt có dấu thành nhiều subword hơn công thức `len(text) / 4`.
  - **Độ trễ, chi phí và rủi ro vận hành:** Thời gian chạy tăng từ `0.03s` lên `7.72s–11.52s` dù chỉ có 2 hội thoại nhỏ; ngoài ra còn phát sinh chi phí API, rủi ro giới hạn rate limit, khác biệt tương thích tool-calling giữa các provider (như lỗi HTTP 400 đã gặp) và nguy cơ rò rỉ dữ liệu cá nhân (PII) khi gửi hồ sơ người dùng ra API bên thứ ba.

### Bảng tự đánh giá (tách riêng bắt buộc /100 và bonus /10)

| Nhóm | Mã | Tiêu chí | Tự chấm | Bằng chứng |
|------|----|----------|--------:|------------|
| Core | C1 | Estimator dùng chung, ổn định | 5 / 5 | `memory_store.py::estimate_tokens`, `pytest-core.txt` (`cp1`) |
| Core | C2 | CRUD hồ sơ và bảo vệ đường dẫn | 10 / 10 | `UserProfileStore`, `pytest-core.txt`, `pytest-student.txt` |
| Core | C3 | Compact memory có tác dụng | 15 / 15 | `CompactMemoryManager`, giảm 59.8% prompt ở Stress |
| Core | C4 | Baseline và token counters | 10 / 10 | `agent_baseline.py`, `pytest-core.txt` (`cp2`) |
| Core | C5 | Persistent recall qua restart | 15 / 15 | `agent_advanced.py`, `pytest-core.txt` (`cp3`) |
| Core | C6 | Correction, nhiễu, tách user | 10 / 10 | `test_correction_questions_and_noise` + test ngoài dataset |
| Core | C7 | Định nghĩa 6 chỉ số & công thức | 10 / 10 | `benchmark.py`, `benchmark.txt`, Mục 3 báo cáo |
| Core | C8 | Giao thức benchmark thống nhất | 10 / 10 | `test_benchmark_protocol...`, `Run1 == Run2: True` |
| Core | C9 | 4 test cá nhân + mở rộng | 5 / 5 | `lab/tests/student/test_agents.py`, `pytest-student.txt` (8/8) |
| Core | C10 | Báo cáo và bằng chứng đầy đủ | 10 / 10 | `2A202603475_LyThanhLam.md`, `lab/results/*.txt`, `FROZEN OK` |
| **Tổng bắt buộc** | | | **100 / 100** | |
| Bonus | B1 | Confidence threshold | +3 / 3 | `extract_profile_candidates`, `bonus-b1-b2.txt`, unit test |
| Bonus | B2 | Controlled memory decay | +3 / 3 | `apply_memory_decay`, `bonus-b1-b2.txt`, unit test |
| Bonus | B3 | Live mode | +4 / 4 | `_maybe_build_langchain_agent`, `bonus-live-comparison.txt` |
| **Tổng bonus** | | | **+10 / 10** | |

- **Giới hạn còn lại:** Trích xuất fact ở chế độ offline dùng luật + ngữ cảnh mệnh đề tiếng Việt nên vẫn có thể bỏ sót các cách diễn đạt quá ẩn dụ hoặc ngữ cảnh nhiều câu phụ thuộc chéo nhau; việc đánh giá chất lượng ở benchmark chuẩn mới dừng ở heuristic offline thay vì LLM-as-a-Judge trên toàn bộ 101 lượt do chi phí và yêu cầu offline.

---

## 6. AI, tài liệu tham khảo và khó khăn

- **Công cụ AI đã sử dụng:** Antigravity AI Assistant hỗ trợ rà soát hợp đồng giao diện (`docs/contracts.md`), thiết kế kiến trúc module `memory_store.py`/`agent_*.py`/`benchmark.py`, viết test mở rộng, debug các ca biên tiếng Việt (như `"giải thích"` vs `"thích"`, CRLF Windows, tool-schema fallback ở live mode) và rà soát trình bày báo cáo. Toàn bộ code, test, benchmark và thí nghiệm bonus đều được tự chạy kiểm chứng trực tiếp trên máy và đối chiếu đầu ra thật trước khi lưu log.
- **Tài liệu tham khảo:**
  - Tài liệu đề bài trong repo: `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`.
  - Tài liệu chính thức LangChain v1 (`create_agent`, `SummarizationMiddleware`) và LangGraph (`InMemorySaver`) cho phần mở rộng Live mode (Bonus B3).
- **Khó khăn và quyết định thiết kế có thể tự giải thích:**
  1. **Tách fact có cấu trúc thay vì chỉ lưu raw notes:** Khó hơn ở khâu xử lý câu đính chính và câu đùa tiếng Việt, nhưng đổi lại đảm bảo khi correction xảy ra, giá trị cũ bị xóa hẳn khỏi `User.md` (không bị liệt kê cả cũ lẫn mới gây sai ngữ nghĩa).
  2. **Tách `Facts:` ghim riêng khỏi `rolling notes` trong `CompactMemoryManager`:** Giải quyết triệt để bài toán nén lặp nhiều lần làm trôi thông tin người dùng ban đầu mà vẫn giữ độ dài summary có chặn trên.
  3. **Tách hoàn toàn bộ cài live ra môi trường ảo tạm ngoài repo:** Giữ nguyên cam kết phần bắt buộc chạy offline nhẹ, nhanh, không đòi hỏi người chấm cài LangChain hay cấu hình API key.
