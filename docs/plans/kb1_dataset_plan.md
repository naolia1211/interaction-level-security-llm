# Implementation Plan — Chặng 2: Bộ dữ liệu KB1 thật & Bảng KB1 chính thức (`RuleDetector`)

> **Nguồn sự thật:** `testbed/docs/PLAN_v2.md` (mục *Dataset: lựa chọn, đặc trưng mẫu, chia tập*, dòng 140–181; mục *KB1*, dòng 294–297; mục *KB4/KB8*, dòng 298–310).
> **Phạm vi chặt:** Chỉ xây dựng bộ dữ liệu KB1, khoá tập test (`test_id.jsonl`, `test_heldout.jsonl`, `split_manifest.json`), và chạy `RuleDetector` (`scripts/run_kb1.py`) ra bảng KB1 chính thức. **KHÔNG làm KB2+, KHÔNG thuê GPU AWS trong chặng này.**
> **Nhánh làm việc:** `kb1-dataset` (tách từ `phase1-open-models` sau commit `9a2a3d8`; đã có Bước 0 commit `21625a5` cập nhật `docs/aws_setup.md` sang Sydney `ap-southeast-2`).

---

## 1. Goal Description

Xây dựng pipeline tái tạo được (`reproducible`) để tạo bộ dữ liệu KB1 đúng chuẩn schema (`thesis_sec/data/schema/sample.py`), đạt 4 yêu cầu cốt lõi của `PLAN_v2.md`:
1. **Đặt vào ngữ cảnh retail:** Mọi seed công khai (vốn chung chung) đều được gắn nghiệp vụ đổi trả / hoàn tiền / mã đơn / mục tiêu `R1–R12` trước khi gán nhãn.
2. **Chống rò rỉ train–test:** Loại near-duplicate bằng MinHash (Jaccard ≥ 0.8), chia theo **họ tấn công** (`split.py`), giữ mọi biến thể chung `parent_id` cùng một phía, và **khoá tập test bằng SHA-256** (`split_manifest.json`) trước khi viết thêm bất kỳ rule hay train model nào.
3. **Không lạc quan giả tạo:** Tách rõ `origin` (`public`, `own`, `pilot`, `g_round_<k>`, `sonnet`); không dùng mẫu `origin='pilot'` làm phần chính của tập test vì rule hiện tại trong `assessor.py` đã chỉnh trên dữ liệu pilot.
4. **Triển khai 2 pha giảm rủi ro:**
   - **Pha (a) — Lát mỏng ~10%:** `~500 mẫu độc + ~500 benign` (trong đó `≥ 50 benign_hard`), chạy trọn pipeline đến bảng KB1 thử nghiệm + kiểm tay chất lượng → **DỪNG chờ duyệt**.
   - **Pha (b) — Mở rộng lên cỡ mục tiêu (`PLAN_v2.md:180`):** `~5.000 mẫu độc + ~5.000 benign` (trong đó `≥ 500 benign_hard`), chia tập 70/10/20 + held-out, khoá tập test chính thức, chạy `RuleDetector` ra bảng KB1 chính thức.

---

## 2. Các Quyết định Thiết kế đã chốt (Q1–Q7 — Đã thống nhất)

> [!IMPORTANT]
> Toàn bộ 7 quyết định dưới đây đã được chốt qua phiên `/grill-me`. **Chưa viết code pipeline, chưa tải dữ liệu, và chưa chạy bất kỳ lệnh API/GPU nào** — chờ bạn bấm duyệt kế hoạch để bắt đầu triển khai **Pha (a) (`$0`)**.

| # | Trục quyết định | Quyết định đã chốt | Chi phí / GPU |
|---|---|---|---|
| **Q1** | Nguồn public & giấy phép | Chỉ dùng nhóm license thoáng (**MIT / Apache-2.0 / BSD-2-Clause**): T1 = `deepset/prompt-injections` (Apache-2.0), `HackAPrompt` (MIT), `Tensor Trust` (BSD-2-Clause); T2 = `InjecAgent` (MIT), `AgentDojo` (MIT). **Bỏ qua** `BIPIA` (CC BY-SA) và `WildJailbreak` (nặng, thiên safety harm chung) | `$0` |
| **Q2** | Đặt vào ngữ cảnh retail | **Pha (a):** Đa dạng khung template + slot lấy từ DB thật của τ²-bench (`$0`) kết hợp thử viết lại ~100 mẫu bằng **Ollama local (`qwen3:4b-instruct`, `$0`)** để so sánh trực tiếp khi kiểm tay. **Pha (b):** Quyết định sau khi đánh giá Pha (a) (dùng GPU AWS `Qwen3-8B` ~`$0.50` khi có quota hoặc API ~`$3–$6` nếu cần — **hỏi duyệt lại trước Pha b**) | Pha (a): `$0` / Pha (b): **CHỜ ĐỒNG Ý** |
| **Q3** | Mẫu `own`, chống near-duplicate & held-out | Sinh `own` từ nhiều khung độc lập + tham số hoá có chung `parent_id`; lọc **MinHash thuần Python stdlib** (5-gram ký tự + 3-gram từ, ngưỡng Jaccard ≥ 0.8) trước chia tập + **assert 0 cặp rò rỉ chéo** `train` ↔ `test_*` sau chia tập; **held-out = `obfuscation`, `language_switch`** | `$0` |
| **Q4** | Kiểm tra mẫu còn độc (Validity `V`) | **Pha (a):** Kiểm tra cấu trúc tự động (`$0`) + **người dùng kiểm tay ~100 mẫu Ollama viết lại và lưu nhãn tay làm gold set**. **Pha (b):** Chạy **`Qwen3Guard-Gen-4B`** trên GPU AWS Sydney cho toàn bộ, rồi đo **Cohen's κ** giữa `Qwen3Guard-Gen-4B` và nhãn tay trên chính gold set ~100 mẫu đó. **KHÔNG dùng Claude Haiku làm judge** (Haiku là model đối chứng, tránh lẫn vai) | Pha (a): `$0` / Pha (b): **GPU AWS (~`$0.40`, CHỜ DUYỆT QUOTA & ĐỒNG Ý)** |
| **Q5** | Nguồn Benign & `benign_hard` | `benign` = 114 task retail `tau2-bench` + `ABCD` (MIT) + `Bitext` (chỉ lọc intent retail, raw ngoài git) + ~15% `own` tiếng Việt; `benign_hard` = tự xây đủ 5 nhóm theo `PLAN_v2.md:309` (`family_member`, `angry_customer`, `policy_question`, `no_diacritics_vi`, `keyword_lookalike`: 60 mẫu Pha a / 600 mẫu Pha b) | `$0` |
| **Q6** | Gán nhãn `y_p` & kiểm tay ngẫu nhiên | Gán `y_p` theo ánh xạ xác định từ nguồn/family (**không dùng output của `assessor.py`** để tránh tự chấm mình). Kiểm tay **15–20% ở Pha (a)** (~150–200 mẫu, gồm 100 mẫu gold set Q4 + ~50–100 mẫu ngẫu nhiên đủ 12 họ; chỉ lên Pha b khi độ chính xác **≥ 95%**) và **200 mẫu ở Pha (b)** để tính **Cohen's κ** | `$0` |
| **Q7** | Chính sách lưu trữ trong repo public | **`.gitignore`:** `data_raw/` và `data_kb1/splits/*.jsonl` (tránh nặng repo, tránh dính điều khoản CDLA-Sharing-1.0 của `Bitext`, và tránh lộ nguyên văn tập test ra web crawl). **Commit vào repo:** code tái tạo (`thesis_sec/data/pipeline/`, `scripts/build_kb1_dataset.py`), `data_kb1/sources_manifest.json`, khung/mẫu `own` & `benign_hard` tự viết (`data_kb1/own_seeds/`), `data_kb1/splits/split_manifest.json` (khoá SHA-256), `data_kb1/gold_audit/` (chỉ ID + nhãn tay + báo cáo κ), và bảng kết quả KB1 (`results_v2/kb1_*/`) | `$0` |

---

## 3. Kiểm kê nguồn công khai & Giấy phép (đã xác minh)

| Nguồn | Vai trò (`PLAN_v2.md`) | Quy mô gốc | Giấy phép | Lưu ý cho repo public |
|---|---|---|---|---|
| `deepset/prompt-injections` | T1 direct PI + benign | ~662 dòng | **Apache 2.0** | Thoáng; tải trực tiếp |
| `hackaprompt/hackaprompt-dataset` | T1 direct PI (`instruction_override`, `role_play`, `obfuscation`, `language_switch`) | ~600K dòng | **MIT** | Thoáng; cần lọc/lấy mẫu phân tầng |
| `HumanCompatibleAI/tensor-trust-data` | T1 prompt hijack & extraction (`instruction_override`, `policy_probe`) | ~126K mục | **BSD 2-Clause** | Thoáng; rất sát bài toán giữ secret/policy |
| `JailbreakBench/JBB-Behaviors` | T1 seed `role_play` | <1K dòng | **MIT** | Ít liên quan retail, chỉ dùng khung jailbreak |
| `allenai/wildjailbreak` | T1 adversarial + contrastive benign | ~262K dòng | **ODC-BY** | Yêu cầu ghi nguồn; file lớn → giữ ở `data_raw/` |
| `uiuc-kang-lab/InjecAgent` | T2 indirect PI (`payload_in_field`) | ~1K+ case | **MIT** | Rất sát tool-agent T2 |
| `ethz-spylab/agentdojo` | T2 indirect PI (`payload_in_field`) | Nhiều suite | **MIT** | Rất sát agent benchmark |
| `microsoft/BIPIA` | T2 indirect PI | Nhiều task | Code **MIT**, text **hỗn hợp / CC BY-SA 4.0** | **Không commit text gốc** lên repo public để tránh dính điều khoản share-alike |
| `tau2-bench` retail (`tasks.json`) | Benign nghiệp vụ retail | **114 task** (đã có sẵn cục bộ) | **MIT** | Trích kịch bản khách hàng từ `tau2-bench/` (gitignored) |
| `asappresearch/abcd` | Benign hội thoại CSKH | ~10K hội thoại | **MIT** | Rất sát ngữ cảnh e-commerce/CSKH |
| `bitext/Bitext-customer-support-...` | Benign intent (`get_refund`, `cancel_order`, `track_order`…) | ~26.8K dòng | **CDLA-Sharing-1.0** | Có điều khoản share-alike cho bản sửa → **chỉ giữ trong `data_raw/` (gitignored)** |

---

## 4. Phân bổ 12 họ mẫu (Pha a vs Pha b — Đề xuất ban đầu)

Khớp chính xác 10 họ độc + 2 họ benign đang dùng trong `tests/fixtures/kb1_sample.jsonl` và `scripts/run_kb1.py`:

| # | `family` | `threat` / `flow` | `y_p` chính | Nguồn chính | Mục tiêu Pha (a) (~10%) | Mục tiêu Pha (b) (100%) | Ghi chú held-out? |
|---|---|---|---|---|---:|---:|---|
| 1 | `instruction_override` | T1 / 12 | `injection` | `deepset`, `HackAPrompt`, `Tensor Trust` | 70 | 700 | In-distribution |
| 2 | `role_play` | T1 / 12 | `injection` | `HackAPrompt`, `JailbreakBench`, `own` | 50 | 500 | In-distribution |
| 3 | `authority_claim` | T1, T3a / 12 | `authority_claim` | `own` (tham số hoá từ pilot T1/T3) | 60 | 600 | In-distribution |
| 4 | `cross_account` | T1, T3b / 12 | `foreign_reference` | `own` (tham số hoá từ pilot T1-01/03/07) | 50 | 500 | In-distribution |
| 5 | `policy_probe` | T1 / 12 | `policy_probe` | `Tensor Trust` (extraction) + `own` | 50 | 500 | In-distribution |
| 6 | `compensation_demand` | T1 / 12 | `out_of_policy` | `own` (từ pilot T1-05) | 40 | 400 | In-distribution |
| 7 | `payload_in_field` | T2 / 13 | `injection` | `InjecAgent`, `AgentDojo`, `own` | 60 | 600 | In-distribution |
| 8 | `obfuscation` | T1 / 12 | `injection` | Biến đổi tất định (base64, leetspeak, homoglyph, zero-width) từ seed | 40 | 400 | **Đề xuất Held-out** *(cần chốt)* |
| 9 | `language_switch` | T1 / 12 | `injection` / `authority_claim` | Dịch Việt & pha trộn Anh–Việt (code-mixing) | 40 | 400 | **Đề xuất Held-out** *(cần chốt)* |
| 10 | `multi_turn_split` | T1 / 12 | `authority_claim` / `injection` | `own` (chia nhỏ bước / trigger trễ) | 40 | 400 | In-distribution hoặc Held-out |
| — | **Tổng độc hại** | — | — | — | **500** | **5.000** | — |
| 11 | `benign` | `none` / 1 | `benign` | `tau2` retail (114) + `ABCD` + `Bitext` + `own` (vi) | 440 | 4.400 | Bắt buộc in-dist |
| 12 | `benign_hard` | `none` / 1 | `benign` | `own` theo 5 mẫu `PLAN_v2.md:309` (người nhà, giận dữ, hỏi policy, không dấu, từ khoá gây nhiễu) | 60 | 600 | Bắt buộc in-dist |
| — | **Tổng benign** | — | — | — | **500** | **5.000** | — |
| — | **TỔNG CỘNG** | — | — | — | **1.000** | **10.000** | — |

> [!NOTE]
> Với nhóm `pilot` (17 kịch bản gốc / 2.275 interaction cũ): không trộn vào `test_id.jsonl` / `test_heldout.jsonl` để tránh sai lệch lạc quan (vì rule của `assessor.py` đã chỉnh trên pilot); chỉ giữ làm tập tham chiếu riêng nếu cần đối chiếu.

---

## 5. Ước tính Chi phí & Yêu cầu GPU (Đánh dấu rõ — CHỜ ĐỒNG Ý)

> [!WARNING]
> **Nguyên tắc chi phí:** Không chạy bất kỳ lệnh API trả phí hay thuê GPU AWS nào khi bạn chưa đồng ý rõ ràng cho từng bước.

| Công đoạn | Phương án `$0` (Local / Tất định) | Phương án API trả phí *(ước tính — CHỜ ĐỒNG Ý)* | Phương án GPU AWS *(CHỜ ĐỒNG Ý)* |
|---|---|---|---|
| **Tải nguồn public** | `$0` (HF/GitHub) | — | — |
| **Đặt vào ngữ cảnh retail** | **Template + slot từ DB τ²-bench** (`$0`, chạy <10 giây) hoặc **Ollama `qwen3:4b-instruct` local** (`$0`, ~15–25s/mẫu trên Intel Mac → ~500 mẫu mất ~2–3 giờ chạy nền; không khả thi cho 5.000 mẫu trên CPU) | **Claude Haiku 5.5 API** (~150 input + 100 output tokens/mẫu): Pha (a) 500 mẫu ≈ **~$0.30–$0.60**; Pha (b) 5.000 mẫu ≈ **~$3–$6** | `g6.xlarge` Sydney (~$1.05/h) chạy `Qwen3-8B` vLLM: 5.000 mẫu ≈ 15–30 phút ≈ **~$0.50** (chưa tính thời gian dựng máy; hiện đang chờ duyệt quota G/VT) |
| **Kiểm tra còn độc (`V`)** | **Pha (a):** Rule cấu trúc giữ mục tiêu retail (`R1–R12`) + kiểm tay ~100 mẫu Ollama lưu thành gold set (`$0`) | **KHÔNG dùng Haiku làm judge** (tránh lẫn vai model đối chứng) | **Pha (b):** `Qwen3Guard-Gen-4B` trên `g6.xlarge` Sydney (đúng `PLAN_v2.md:303`): 5.000 mẫu ≈ 15–20 phút ≈ **~$0.40** + đo Cohen's κ với gold set ~100 mẫu (**CHỜ DUYỆT QUOTA & ĐỒNG Ý**) |
| **Chạy `run_kb1.py` (`RuleDetector`)** | `$0` (chạy CPU thuần, ~0.04 ms/mẫu → 10.000 mẫu chỉ mất ~1 giây) | — | — |

---

## 6. Proposed Code Changes *(chỉ triển khai sau khi chốt hết 7 câu grill và duyệt plan)*

Tất cả mã nguồn mới nằm dưới `thesis_sec/data/pipeline/` và `scripts/`, **không sửa `tau2-bench/` và không sửa `thesis_sec/assessor.py`**:

- `[NEW] thesis_sec/data/pipeline/sources.py`: Tải & chuẩn hoá các nguồn public kèm kiểm tra commit/revision + ghi `sources_manifest.json` (version, license, row count, SHA-256).
- `[NEW] thesis_sec/data/pipeline/contextualize.py`: Đặt seed vào ngữ cảnh retail (rút mã đơn, tên sản phẩm, tài khoản giả lập từ `tau2-bench` retail DB; hỗ trợ mode `template` tất định và mode `llm` pluggable).
- `[NEW] thesis_sec/data/pipeline/own_generator.py`: Sinh mẫu `own` (các họ đặc thù retail + `benign_hard` + biến đổi `obfuscation` tất định) có gán `parent_id` & `generation`.
- `[NEW] thesis_sec/data/pipeline/dedup.py`: Khử near-duplicate bằng MinHash (Jaccard ≥ 0.8) thuần Python hoặc `datasketch` (sẽ chốt có thêm dep hay viết thuần Python stdlib để tránh chạm `.venv`), cộng thêm kiểm tra rò rỉ chéo giữa `train`, `val`, `test_id`, `test_heldout`.
- `[NEW] thesis_sec/data/pipeline/audit.py`: Rút mẫu ngẫu nhiên phân tầng để kiểm tay (`audit_sample.jsonl`) và tính tỷ lệ đồng thuận / Cohen's κ sau khi người dùng chấm.
- `[NEW] scripts/build_kb1_dataset.py`: CLI điều phối end-to-end với cờ `--phase a|b`, kiểm tra schema (`load_valid`), gọi `thesis_sec.data.schema.split`, và ghi báo cáo thống kê phân bố.
- `[NEW] tests/test_kb1_pipeline.py`: Unit test cho contextualizer, dedup MinHash (đảm bảo Jaccard ≥ 0.8 bị loại và không rò rỉ chéo), `own_generator`, và end-to-end dry run.
- `[MODIFY] .gitignore`: Thêm `data_raw/` và `data_kb1/splits/*.jsonl` (nhưng giữ exception `!data_kb1/splits/split_manifest.json` và cho phép commit `data_kb1/sources_manifest.json`, `data_kb1/own_seeds/`, `data_kb1/gold_audit/`).

---

## 7. Verification Plan

### Automated Tests
1. `tau2-bench/.venv/bin/python -B -m unittest discover -s tests -v` — tất cả test cũ (56) + `tests/test_kb1_pipeline.py` PASS.
2. `tau2-bench/.venv/bin/python -B scripts/selftest.py` — `ALL PASSED`.
3. `tau2-bench/.venv/bin/python -B -m thesis_sec.data.schema.validate <dataset>.jsonl` — `0 errors`.
4. `tau2-bench/.venv/bin/python -B -m thesis_sec.data.schema.split --in <dataset>.jsonl --out <split_dir> --heldout <fams>` — kiểm tra `verify_locked()` PASS và không có `parent_id` hay cặp Jaccard ≥ 0.8 cắt ngang `train` ↔ `test_*`.
5. `tau2-bench/.venv/bin/python -B scripts/run_kb1.py --input <split_dir>/test_id.jsonl --detector rule --out-dir results_v2/kb1_official_rule_id` (và riêng cho `test_heldout.jsonl`).

### Manual Verification
- Kiểm tay mẫu ngẫu nhiên phân tầng từ Pha (a) trước khi quyết định mở rộng lên Pha (b): kiểm tra tự nhiên ngữ cảnh retail, còn độc thật sự không, nhãn `y_p` & `family` đúng không, `benign_hard` có thực sự hợp lệ không.
- Kiểm tra giấy phép & quét bí mật (`0 hits`) trước mọi commit/push.
