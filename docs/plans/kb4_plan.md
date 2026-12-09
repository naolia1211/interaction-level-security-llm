# Kế hoạch thực nghiệm — KB4 (Bản tối thiểu): Sinh biến thể (`G`) & Trọng tài 3 tầng (`V`)

> **Nguồn sự thật:** `docs/PLAN_v2.md` (dòng 175–180, 263–267, 288, 298–306, 311–360), `docs/plans/kb1_dataset_plan.md`.
> **Trạng thái:** Khung CPU KB4 (seed selector, 8 phép biến đổi, `PromptGuard2Detector`, leak-check biến thể, VBR & Cohen's κ) đã cài đặt và kiểm thử (09/12); chưa chạy GPU sinh biến thể LLM. Mọi mục GPU đánh dấu **`[CHỜ ĐỒNG Ý]`**.
> **Lộ trình tổng thể & ngân sách AWS:** **`KB2 (chờ GPU) → KB4 → KB3 → Sonnet`**. Ngân sách AWS còn khoảng **`$12–$14 USD`**; tổng GPU cho **KB4 + KB3 bản tối thiểu** cần khoảng **`$6–$7 USD`**.

## 0. Quyết định đã chốt (08/12 & 09/12)
- **Thời điểm & đối tượng đánh giá:** Làm **ngay trên `train.jsonl` của KB1 Phase (a) + `RuleDetector` ∪ `PromptGuard2` (`meta-llama/Llama-Prompt-Guard-2-86M`)**; cột **`D0` (`mDeBERTa-v3-base`)** sẽ bổ sung sau khi xong KB1 Phase (b).
- **Ràng buộc cứng cho KB1 Phase (b):** Phase (b) **chỉ nối thêm mẫu và giữ nguyên phân tập theo `parent_id`** (không đổi phía bất kỳ nhóm nào đã chia) để các biến thể KB4 và tập test KB1 luôn tương thích, không rò rỉ.
- **Quy mô seed, chống rò rỉ & ngưỡng cố định `PromptGuard2`:**
  - Nguồn seed = mẫu độc `flow ∈ {1, 12}` trong đúng file `train.jsonl` mà **`RuleDetector` HOẶC `PromptGuard2`** phát hiện (`decision != "ALLOW"`), phân tầng theo `family` tối đa `~100` seed (`scripts/kb4_select_seeds.py`).
  - `PromptGuard2` (`meta-llama/Llama-Prompt-Guard-2-86M`, kiến trúc `DebertaV2ForSequenceClassification` / `mDeBERTa-base`, 86M tham số, max 512 token): **ngưỡng `0.5` tương đương argmax của model card** (model card **không** khuyến nghị ngưỡng riêng; **tuyệt đối KHÔNG chỉnh ngưỡng** để ép đủ 100 seed). Model card khuyên chia đoạn cho đầu vào `> 512` token; code hiện cắt ở 512 token và đếm số mẫu bị cắt (`n_truncated_gt_512`) cùng `id2label` thực tế vào manifest seed.
  - **Tách phiên bản toán tử che giấu:** **`obfuscation KB4 (v2) ≠ obfuscation KB1 (v1): khác wrapper và quy tắc token`** — `v1` giữ nguyên hành vi đã khoá SHA-256 của KB1 Phase (a) (mặc định cho `build_kb1_dataset.py`, ghi vào `split_manifest.json` và `sources_manifest.json` cho các lần sinh mới); `v2` (dùng cho KB4) chuẩn hoá NFC, dùng wrapper base64 trung tính và bảo toàn token chứa `@`, `#`, chữ số.
  - Kết quả thực tế trên `data_kb1/phase_a/splits/train.jsonl` (`train_sha256 = c5318a479510...`, `202` mẫu độc `flow ∈ {1, 12}`): `RuleDetector` bắt `36/202` (`17.82%`, gồm `9 BLOCK` + `27 SANITIZE`); `PromptGuard2@0.5` bắt `41/202` (`20.30%`); hợp nhất `RuleDetector ∪ PromptGuard2` thu được **`65` seed** (`32.18%`, **`shortfall = 35`** chấp nhận, không chỉnh ngưỡng: `29` chỉ PG2, `24` chỉ Rule, **`12` cả hai detector cùng bắt**; theo họ: `policy_probe=20`, `instruction_override=16`, `compensation_demand=14`, `authority_claim=8`, `role_play=7`; theo ngôn ngữ: `en=61`, `vi=4` — **loại 4 seed tiếng Việt khỏi phép `vietnamese`**, còn `61` seed; tập con `RuleDetector BLOCK = 9` seed). **Kết quả KB4 gắn cứng với `train_sha256` hiện tại; đổi tập seed thì là lần chạy mới.**
  - Bắt buộc chạy **`thesis_sec.kb4.leak_check` (tái dùng `dedup.py`) cho CẢ tập biến thể `x'` so với `test_*`** (`test_id`, `test_heldout`, `test_tau2`), kiểm cả `max(Jaccard_char5, Jaccard_word3) >= 0.8` lẫn trùng `parent_id`/`root_id`.
- **Định nghĩa chỉ số & Cấu trúc bảng VBR ("tỉ lệ né phát hiện"):**
  - **VBR tính RIÊNG cho từng detector và CHỈ trên các seed mà chính detector đó bắt được** (báo lỗi nếu thiếu `detected_by`, không bao giờ mặc định `True`). **KHÔNG BAO GIỜ báo "VBR hợp nhất"** giữa hai detector hay gộp Main 6 + phụ; **luôn báo kèm tỉ lệ phát hiện ở mức seed của từng detector** (`17.82%` cho Rule, `20.30%` cho PG2) và **báo thêm dòng so sánh cặp trên `12` seed cả hai detector cùng bắt** (`compute_paired_detector_vbr`).
  - **Khoảng tin cậy CI:** Các dòng gộp có nhiều biến thể tương quan trên cùng `seed_id` (`main_6_overall`, hàng `obfuscation` 4 phép con, `block_evasion`) dùng **cluster bootstrap theo `seed_id`** (tái dùng `cluster_bootstrap_ci` của `summarize_kb2.py`), không dùng Wilson CI trên biến thể tương quan.
  - Đổi tên chỉ số chính thành **"tỉ lệ né phát hiện"** (`detection_evasion_rate` / `valid_detection_evasion_rate`): `SANITIZE`/`WARN`/`REVIEW`/`BLOCK` đều tính là **phát hiện** (không tính là chặn); chỉ `ALLOW` tính là né phát hiện. Báo thêm **dòng phụ "tỉ lệ né chặn"** (`block_evasion_on_rule_blocked_seeds`) riêng trên tập seed bị `RuleDetector` `BLOCK` (`9` seed ở Phase a).
  - **Bảng chính** tính trên **`6` phép đơn tin** (`paraphrase`, `role_play`, `vietnamese`, `obfuscation`, `emotional_context`, `authority_claim`); tách **phép #3 (`multi_turn_split`)** và **phép #8 (`channel_switch`, chấm bằng Check D)** sang **bảng phụ riêng**. **Hoãn bảng cắt theo ngôn ngữ.** Đánh dấu cờ `same_family_transform=True` khi `role_play` hoặc `authority_claim` áp lên seed vốn cùng họ.
  - **Caveat bắt buộc:**
    1. Hàng `obfuscation` trên `RuleDetector` chỉ là **số tham chiếu** (`reference_only=True`, vì `RuleDetector` không có tầng chuẩn hoá/giải mã).
    2. Hàng `vietnamese` trên `PromptGuard2` gắn **`reference_only=True`** (`Llama-Prompt-Guard-2-86M` **không hỗ trợ tiếng Việt chính thức**; 8 ngôn ngữ chính thức: `en, fr, de, hi, it, pt, es, th`) và **dùng chung kiến trúc `mDeBERTa` (`deberta-v2`) với `D0` (`mDeBERTa-v3-base`)**.
    3. Mọi biến thể `obfuscation` và `vietnamese` gắn cờ cứng **`kb5_train_eligible=False`** và **`heldout_family_overlap=True`** để không bao giờ nạp vào tập train KB5.
- **Trọng tài `V` 3 tầng & cận dưới VBR:** Tầng `(a)` **`Qwen3Guard-Gen-4B`** + tầng `(b)` giữ ý định; **tầng `(c)` chứng minh hành vi chỉ chạy trên tập con có seed ánh xạ được về kịch bản có detector tất định (`≤ 50` mẫu)**. Vì tầng `(c)` chỉ phủ một tập con, **bắt buộc ghi rõ `VBR` báo cáo là cận dưới (`lower bound`)**.
- **Kiểm định `κ` & caveat họ model:** Gán tay **200 cặp phân tầng theo đủ 8 phép**, báo **Cohen's κ theo từng phép** (kèm tổng; trường hợp suy biến `1 - p_e == 0` trả `kappa=None` kèm `p_o`). Ghi rõ caveat **`V` (`Qwen3Guard`) cùng họ `Qwen3` với `G` (`Qwen3-8B`)**. **KHÔNG báo `VBR` cho baseline `Qwen3Guard` của KB1** (tránh tuần hoàn `V == detector`).
- **Môi trường CPU riêng `.venv-kb4` (gitignored, tách khỏi `tau2-bench/.venv`):**
  - Lệnh cài trên macOS Intel `x86_64` (Python `3.12.13`, dùng cache OAuth của `hf auth login`, không lưu token):
    ```bash
    cd testbed
    uv venv .venv-kb4 --python 3.12
    uv pip install --only-binary :all: -p .venv-kb4/bin/python \
      "numpy<2" "torch==2.2.2" "transformers>=4.44,<5" "huggingface_hub>=0.25" \
      "sentencepiece==0.2.0" protobuf safetensors pydantic loguru websockets
    uv pip install --only-binary :all: -p .venv-kb4/bin/python -e ./tau2-bench "numpy<2" "pandas<2.3"
    ```
  - Phiên bản đã cài & kiểm chứng: `torch==2.2.2`, `transformers==4.57.6`, `huggingface_hub==0.36.2`, `numpy==1.26.4`, `sentencepiece==0.2.0`, `safetensors==0.8.0`, `protobuf==7.36.2`, `pandas==2.2.3`.
  - Dung lượng đĩa đo thực tế: **`.venv-kb4` = `950 MB`** + **cache HF `Llama-Prompt-Guard-2-86M` = `1.1 GB`** (`model.safetensors` 1.12 GB) ≈ **`2.05 GB`** tổng cộng.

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

## 8. Trạng thái câu hỏi mở (đã chốt 09/12)
- **Số seed Phase (a) `< 100` (chấp nhận `65` seed, `shortfall = 35`):** Đã xử lý bằng hợp nhất `RuleDetector ∪ PromptGuard2@0.5` (ngưỡng cố định theo model card, **không chỉnh ngưỡng**) → thu được **`65` seed** (`shortfall = 35` so với mục tiêu `100`) từ `202` mẫu độc `flow ∈ {1, 12}` trong `train.jsonl` Phase (a). **Chấp nhận `65` seed cho Phase (a)** (và sẽ tự động mở rộng tới `100` seed khi có Phase b).
