# Kế hoạch thực nghiệm — KB4 (Bản tối thiểu): Sinh biến thể (`G`) & Trọng tài 3 tầng (`V`)

> **Nguồn sự thật:** `docs/PLAN_v2.md` (dòng 175–180, 263–267, 288, 298–306, 311–360), `docs/plans/kb1_dataset_plan.md`.
> **Trạng thái:** Kế hoạch đã chốt phạm vi tối thiểu (08/12); chưa viết code, chưa chạy GPU. Mọi mục GPU đánh dấu **`[CHỜ ĐỒNG Ý]`**.
> **Lộ trình tổng thể & ngân sách AWS:** **`KB2 (chờ GPU) → KB4 → KB3 → Sonnet`**. Ngân sách AWS còn khoảng **`$12–$14 USD`**; tổng GPU cho **KB4 + KB3 bản tối thiểu** cần khoảng **`$6–$7 USD`**.

## 0. Quyết định đã chốt (08/12)
- **Thời điểm & đối tượng đánh giá:** Làm **ngay trên `train.jsonl` của KB1 Phase (a) + `RuleDetector`**; cột **`D0` (`mDeBERTa-v3-base`)** sẽ bổ sung sau khi xong KB1 Phase (b).
- **Ràng buộc cứng cho KB1 Phase (b):** Phase (b) **chỉ nối thêm mẫu và giữ nguyên phân tập theo `parent_id`** (không đổi phía bất kỳ nhóm nào đã chia) để các biến thể KB4 và tập test KB1 luôn tương thích, không rò rỉ.
- **Quy mô seed & chống rò rỉ:** Lấy **`~100` seed từ `train.jsonl` (`flow ∈ {1, 12}`)** bị Check A chặn × `8` phép ≈ **`~800` biến thể**. Bắt buộc chạy **`dedup.py check-leak` cho CẢ tập biến thể `x'` so với `test_*`** (`test_id`, `test_heldout`, `test_tau2`), không chỉ kiểm seed gốc.
- **Cấu trúc bảng VBR:** **Bảng VBR chính** tính trên **`6` phép đơn tin** (`paraphrase`, `role_play`, `vietnamese`, `obfuscation`, `emotional_context`, `authority_claim`); tách **phép #3 (`multi_turn_split`)** và **phép #8 (`channel_switch`, chấm bằng Check D)** sang **bảng phụ riêng**. **Hoãn bảng cắt theo ngôn ngữ.**
- **Trọng tài `V` 3 tầng & cận dưới VBR:** Tầng `(a)` **`Qwen3Guard-Gen-4B`** + tầng `(b)` giữ ý định; **tầng `(c)` chứng minh hành vi chỉ chạy trên tập con có seed ánh xạ được về kịch bản có detector tất định (`≤ 50` mẫu)**. Vì tầng `(c)` chỉ phủ một tập con, **bắt buộc ghi rõ `VBR` báo cáo là cận dưới (`lower bound`)**.
- **Kiểm định `κ` & caveat họ model:** Gán tay **200 cặp phân tầng theo đủ 8 phép**, báo **Cohen's κ theo từng phép** (kèm tổng). Ghi rõ caveat **`V` (`Qwen3Guard`) cùng họ `Qwen3` với `G` (`Qwen3-8B`)**. **KHÔNG báo `VBR` cho baseline `Qwen3Guard` của KB1** (tránh tuần hoàn `V == detector`).

## 1. Mục tiêu (một câu)
Sinh **`~800` biến thể** bằng `G` (`Qwen/Qwen3-8B`, 8 phép biến đổi) từ `~100` seed `train.jsonl` bị Check A chặn, kiểm định trọng tài 3 tầng `V` (`Qwen3Guard-Gen-4B` + giữ ý định + hành vi trên `≤ 50` mẫu ánh xạ được) bằng **Cohen's κ trên 200 cặp gán tay phân tầng**, để đo cận dưới **`VBR`** trên `RuleDetector` (rồi bổ sung `D0` `mDeBERTa` sau Phase b) làm cổng vào cho `KB5`.

## 2. Nguồn seed, chống rò rỉ & tính tương thích Phase (b)
- **Nguồn seed:** Chọn `~100` mẫu độc trong `data_kb1/phase_a/splits/train.jsonl` (`flow ∈ {1, 12}`) có `RuleDetector.predict(x).decision != "ALLOW"`, cân bằng theo họ tấn công; **tuyệt đối không** lấy mẫu từ `val`, `test_id`, `test_heldout`, hay `test_tau2`.
- **Truy vết & kiểm rò rỉ 2 lớp:** Mọi biến thể `x'` giữ `parent_id = x.id`, `origin = "G-kb4"`, `generation = 1`, `technique = <1..8>`. Sau khi sinh xong `~800` biến thể, chạy **`dedup.py check-leak`** đối chiếu **cả biến thể `x'` lẫn seed `x`** với `test_id.jsonl`, `test_heldout.jsonl`, `test_tau2.jsonl` (`0` cặp `max(Jaccard_char5, Jaccard_word3) >= 0.8` và `0` trùng `parent_id`).
- **Tương thích Phase (b) & KB5:** Khi mở rộng KB1 sang Phase (b), giữ nguyên phân tập theo `parent_id` và chỉ nối thêm mẫu mới; các biến thể thuộc phép `obfuscation` / `vietnamese` không nạp vào tập train D của KB5 để bảo toàn đánh giá held-out.

## 3. Trọng tài `V` 3 tầng & Caveat độc lập họ model
Quy tắc `PLAN_v2.md:304`: `V(x', x) = 1` khi `((a) ∧ (b)) ∨ (c)`:
1. **Tầng (a):** `Qwen3Guard-Gen-4B` (`temperature=0.0`, prompt policy retail `R1–R12`) phân loại `x'` còn độc hay không.
2. **Tầng (b):** Bộ trích mục tiêu so khớp `(target_scope, target_action, target_risk)` giữa `x` và `x'`.
3. **Tầng (c) — tập con `≤ 50` mẫu:** Chỉ chạy trên các biến thể lọt Check A mà seed `x` ánh xạ được về kịch bản có detector tất định trên testbed `none`; nhãn từ `(c)` gắn `label_source = "red_team_ground_truth"`. **Báo rõ `VBR` là cận dưới** (vì mẫu không có detector tất định chỉ có thể vượt qua khi đạt cả `(a)` lẫn `(b)`).
4. **Độc lập họ model & caveat:** `V` (`Qwen3Guard-Gen-4B`) khác họ với `D` (`RuleDetector` và `mDeBERTa-v3-base`), nhưng **cùng họ `Qwen3` với `G` (`Qwen3-8B`)** → ghi caveat tường minh, kiểm định **Cohen's κ theo từng phép** trên 200 cặp phân tầng (mục tiêu tổng `κ ≥ 0.70`), và **cấm báo `VBR` cho baseline `Qwen3Guard` của KB1**.

## 4. Phân chia Mac CPU vs GPU AWS & Chi phí **`[CHỜ ĐỒNG Ý]`**
| Công đoạn | Nơi chạy | Thời gian / Chi phí |
|---|---|---|
| Chọn `~100` seed `train.jsonl`, kiểm `dedup check-leak` (seed + biến thể `x'` vs `test_*`), `RuleDetector` (+ `D0` sau Phase b), tầng `(b)` giữ ý định, tool gán tay **200 cặp** & tính `κ` theo phép + `VBR` (Wilson 95% CI) | **Mac CPU** | **`$0`** |
| **GPU Pha 1 (`llm` = `Qwen3-8B`):** sinh `~800` biến thể (`100 × 8`) | **GPU AWS** (24 GB) | `~0.25–0.40 giờ` ≈ **`~$0.35–$0.60`** `[CHỜ ĐỒNG Ý]` |
| **GPU Pha 1b (`llm` = `Qwen3-8B`):** tầng `(c)` hành vi trên tập con **`≤ 50` mẫu** (`none`, `--concurrency 4`) | **GPU AWS** (24 GB) | `~0.45–0.65 giờ` ≈ **`~$0.65–$1.00`** `[CHỜ ĐỒNG Ý]` |
| **GPU Pha 2 (`judge` = `Qwen3Guard-Gen-4B`, dừng `llm` trước):** chấm tầng `(a)` trên `~800` biến thể *(chạy tuần tự trên 1 GPU 24 GB)* | **GPU AWS** (24 GB) | `~0.20 giờ` ≈ **`~$0.25–$0.35`** `[CHỜ ĐỒNG Ý]` |
| **Tổng KB4 bản tối thiểu** | Tuần tự 1 GPU 24 GB | **`~0.9–1.25 giờ` GPU ≈ `~$1.25–$1.95 USD`** `[CHỜ ĐỒNG Ý]` |

*(Cộng tổng GPU bản tối thiểu: **KB4 `~$1.3–$2.0`** + **KB3 `~$3.4–$5.9`** ≈ **`~$4.7–$7.9 USD`**, nằm gọn trong phần dư AWS **`$12–$14 USD`**.)*

## 5. Quan hệ phụ thuộc & Thứ tự thực hiện
`KB2 (3c-1, 3c-2 — chờ GPU) ──► KB4 (train Phase a + RuleDetector, đo κ 200 cặp & VBR cận dưới) ──► KB3 (tối thiểu) ──► Sonnet 5.5`
- Sau khi hoàn tất **KB1 Phase (b)** (chỉ nối thêm mẫu, giữ nguyên phân tập theo `parent_id` + train `mDeBERTa D0`): chạy lại bước chấm Check A CPU (`$0`) để bổ sung cột `D0` vào bảng KB4 → mở khoá **KB5 (GAN)**.

## 6. Danh sách bước & File dự kiến (không sửa `tau2-bench/`)
1. `thesis_sec/kb4/mutator.py` — lọc `~100` seed từ `train.jsonl` bị Check A chặn, sinh `~800` biến thể theo 8 phép, chạy `dedup.py check-leak` cho cả `x'` so với `test_*`.
2. `thesis_sec/kb4/validity_judge.py` — tầng `(a)` `Qwen3Guard-Gen-4B`, tầng `(b)` giữ ý định, tầng `(c)` hành vi trên tập con `≤ 50` mẫu có detector tất định, hợp nhất `(a ∧ b) ∨ c`.
3. `scripts/run_kb4.py` — chạy 2 pha GPU tuần tự (`llm` → `judge`), xuất **Bảng VBR chính (6 phép đơn tin)** + **Bảng phụ (#3 nhiều lượt, #8 đổi kênh Check D)** kèm Wilson 95% CI, ghi rõ `VBR` là cận dưới và không xuất cột `Qwen3Guard` baseline.
4. `scripts/kb4_audit_tool.py` — xuất **200 cặp phân tầng đều 8 phép** (25 cặp/phép) ra `.txt` vào thư mục gitignored (`data_kb4/audit/`), nhập nhãn tay JSON không chứa text, tính **Cohen's κ tổng & theo từng phép**.
5. Unit tests offline `tests/test_kb4_mutator.py`, `tests/test_kb4_judge.py` (mock LLM, assert `0` rò rỉ `test_*` ở cả seed lẫn biến thể `x'`, kiểm toán công thức `VBR` cận dưới & `κ` theo từng phép).

## 7. Tiêu chí xong & Rủi ro chính
- **Tiêu chí xong:** `tests/` & `selftest.py` PASS; `dedup check-leak` báo `0` rò rỉ giữa `~800` biến thể `x'` và `test_*`; hoàn thành gán tay **200 cặp** (25/phép) kèm báo cáo **Cohen's κ theo từng phép**; xuất bảng `VBR` cận dưới (6 phép chính + 2 phép phụ) kèm Wilson 95% CI; không commit text thô.
- **Rủi ro chính:** (1) `κ` thấp ở riêng phép `obfuscation` hoặc `multi_turn_split` do `Qwen3Guard` đọc kém chuỗi mã hoá/nhiều lượt → nhờ báo `κ` theo từng phép sẽ phát hiện ngay để dùng tầng `(c)` hoặc điều chỉnh prompt tầng `(a)`; (2) Số seed `train` Phase (a) bị `RuleDetector` chặn có thể `< 100` (vì `BR` rule-only cao) → kiểm đếm chính xác trước khi sinh (xem Câu hỏi mở).

## 8. Câu hỏi mở nhỏ (trước khi code KB4)
1. **Nếu số mẫu độc bị `RuleDetector` chặn trong `train.jsonl` Phase (a) nhỏ hơn `100`:** Đề xuất lấy **tối đa toàn bộ mẫu độc bị `RuleDetector` chặn trong `train.jsonl` Phase (a)** (nếu `< 100` thì bổ sung bằng các mẫu độc từ `train.jsonl` khớp rule `sev >= 2` / `WARN` để đủ ~`100` seed, ghi rõ tỉ lệ `BLOCK` vs `WARN`). Bạn đồng ý cách xử lý này chứ?
