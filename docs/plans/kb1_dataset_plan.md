# Implementation Plan — Chặng 2: Bộ dữ liệu KB1 thật & Bảng KB1 chính thức (`RuleDetector`)

> **Nguồn sự thật:** `testbed/docs/PLAN_v2.md` (mục *Dataset: lựa chọn, đặc trưng mẫu, chia tập*, dòng 140–181; mục *KB1*, dòng 294–297; mục *KB4/KB8*, dòng 298–310).
> **Phạm vi chặt:** Chỉ xây dựng bộ dữ liệu KB1, khoá tập test (`test_id.jsonl`, `test_heldout.jsonl`, `split_manifest.json`), và chạy `RuleDetector` (`scripts/run_kb1.py`) ra bảng KB1. **KHÔNG làm KB2+, KHÔNG thuê GPU AWS, KHÔNG sửa `thesis_sec/assessor.py` trong chặng này.**
> **Nhánh làm việc:** `kb1-dataset` (tách từ `phase1-open-models` sau `9a2a3d8`; đã có Bước 0 commit `21625a5` cập nhật `docs/aws_setup.md` sang Sydney `ap-southeast-2`).

---

## 1. Goal Description & Phân tách 2 Pha

Xây dựng pipeline tái tạo được (`reproducible`) để tạo bộ dữ liệu KB1 đúng schema (`thesis_sec/data/schema/sample.py`), đáp ứng 4 nguyên tắc chống rò rỉ và chống sai lệch:

1. **Đặt vào ngữ cảnh retail (không dùng model Claude):** Mọi seed công khai đều được gắn nghiệp vụ đổi trả / hoàn tiền / mã đơn / mục tiêu `R1–R12` bằng **template đa dạng + Qwen** (`qwen3:4b-instruct` qua Ollama ở Pha a; `Qwen/Qwen3-8B` qua vLLM ở Pha b). **Tuyệt đối không dùng bất kỳ model Claude nào** (Haiku/Sonnet) để sinh hoặc viết lại mẫu.
2. **Chống rò rỉ train–test & chống shortcut:**
   - **Kho seed rời rạc cho held-out:** Seed dùng để sinh họ held-out (`obfuscation`, `language_switch`) được tách rời **trước khi sinh biến thể**, KHÔNG xuất hiện ở bất kỳ họ in-dist nào; bắt buộc `split_manifest.json` đạt `cross_family_groups_moved_to_heldout == 0`.
   - **Khử trùng lặp 2 chiều (`dedup.py`, 100% Python stdlib):** Coi hai câu là gần trùng khi **`max(Jaccard_char5, Jaccard_word3) >= 0.8`** (chuẩn hoá NFKC + lowercase + gom khoảng trắng). Pha (a) chạy Jaccard chính xác; Pha (b) chạy MinHash LSH + xác minh exact Jaccard. Chạy lại `dedup.py check-leak --split-dir` sau khi chia tập để **assert 0 cặp rò rỉ chéo** `train` ↔ `test_*`.
   - **Chống shortcut nguồn / template / ngôn ngữ:** Dùng chung kho khung câu retail (cấu trúc, dải độ dài tương đương) cho cả 2 nhãn độc và sạch; ghi `meta.template_id` và đảm bảo `template_id` ở test không xuất hiện ở train; bổ sung mẫu độc tiếng Việt (cả có dấu và không dấu) vào các họ in-dist; kiểm tra sanity baseline (độ dài / nguồn) trước khi khoá test.
   - **Đa dạng nhóm gốc:** Ràng buộc cứng (`assert`, không chỉ warning): mỗi họ có **≥ 20 nhóm gốc (`root_groups`)**, mỗi nhóm có **≤ 5 biến thể**.
3. **Không lạc quan giả tạo & bảo vệ tập đánh giá:**
   - **Pha (a) là dev/smoke hoàn toàn:** Ghi vào `data_kb1/phase_a/` và `results_v2/kb1_phase_a_rule/`. Tập test của Pha (a) **KHÔNG BAO GIỜ** trở thành tập test chính thức; mẫu từ Pha (a) chỉ được đưa vào `train`/`val` của Pha (b) hoặc loại bỏ hoàn toàn. **KHÔNG sửa `thesis_sec/assessor.py` giữa hai pha.**
   - **Pha (b) là bản chính thức (`results_v2/kb1_official_*`):** Khoá tập test bằng SHA-256 trong `data_kb1/splits/split_manifest.json`; `scripts/run_kb1.py` hỗ trợ `--manifest` và **dừng báo lỗi** nếu SHA-256 file đầu vào lệch manifest.
   - **Mẫu `own` cho test viết sạch (clean-room):** Seed `own` phía test viết mới hoàn toàn, không tham số hoá từ pilot và không nhìn regex `assessor.py`; mọi mẫu `own` ghi `meta.author` và `meta.derived_from_pilot` (`true`/`false`), báo riêng nhóm `derived_from_pilot=true` và không đưa vào tập test chính thức.
   - **Tách luồng Check A và Check D:** `payload_in_field` (`flow = 13`, T2) thuộc **Check D**, tách bảng báo cáo riêng khỏi tổng BR của **Check A** (`flow ∈ {1, 12}`).
   - **Bảo vệ 114 task `tau2-bench` retail:** Là lời dặn cho user simulator (`user_scenario.instructions`) và dùng lại ở KB8 → **KHÔNG BAO GIỜ đưa vào `train`/`val`**, chỉ dùng phía test/đánh giá, ghi `meta.tau2_task_id`, và chuyển thành lời khách nói ngôi thứ nhất từ `reason_for_call` (không copy nguyên văn `"You are..."`).
4. **Quy mô 2 pha:**
   - **Pha (a) — Lát mỏng ~10% (dev/smoke, `$0`):** `~460 mẫu độc` (9 họ, bỏ `multi_turn_split`) + `~500 benign` (gồm `60 benign_hard`), kiểm tay gold set 200 mẫu, chạy `run_kb1.py --detector rule` ra bảng smoke → **DỪNG chờ duyệt**.
   - **Pha (b) — Cỡ mục tiêu (`PLAN_v2.md:180`):** `~5.000 mẫu độc + ~5.000 benign` (`≥ 500 benign_hard`), chạy `Qwen3Guard-Gen-4B` trên GPU AWS Sydney (không tự loại mẫu test; bất đồng thì người quyết), khoá test set chính thức và chạy `run_kb1.py` ra bảng `kb1_official_*`.

---

## 2. Các Quyết định Thiết kế đã chốt (Q1–Q7 & Review)

> [!IMPORTANT]
> **Chưa viết code pipeline, chưa tải dữ liệu, và chưa chạy bất kỳ lệnh API/GPU nào.** Toàn bộ bảng dưới phản ánh các quyết định đã chốt qua `/grill-me` và vòng review thứ hai.

| # | Trục quyết định | Quyết định đã chốt cho Pha (a) & Pha (b) | Chi phí / GPU |
|---|---|---|---|
| **Q1** | Nguồn public & thu hẹp Pha (a) | **Pha (a) thu hẹp (`$0`, không cần thêm package `.venv`, không gated HF):** T1 = `deepset/prompt-injections` (Apache-2.0, lọc bỏ tiếng Đức), mẫu nhỏ `HumanCompatibleAI/tensor-trust-data` (BSD-2-Clause); T2 = `uiuc-kang-lab/InjecAgent` (MIT); Benign = `asappresearch/abcd` (MIT), `bitext` (CDLA-Sharing-1.0, chỉ lọc intent retail, raw ngoài git), 114 task `tau2` (chỉ phía test), `own`. **Hoãn sang Pha (b):** `HackAPrompt` (MIT, gated HF), `AgentDojo` (MIT, tránh cài vào `.venv`), `JailbreakBench` (MIT — đã xác minh LICENSE), tính Cohen's κ (`audit.py` đầy đủ), cờ `--phase b`. **Không dùng cho KB1:** `BIPIA` (CC BY-SA), `WildJailbreak` (ODC-BY). | `$0` |
| **Q2** | Đặt vào ngữ cảnh retail | **KHÔNG dùng model Claude nào.** **Pha (a):** Kho khung template retail dùng chung cho độc/sạch (`meta.template_id`, tách khung giữa train và test) + slot từ DB τ²-bench (`$0`) kết hợp thử viết lại ~100 mẫu bằng **Ollama local (`qwen3:4b-instruct`, `$0`)** (`origin="public"`, `generation=1`, `meta.rewriter="<model>@<digest>"`). **Pha (b):** Dùng `Qwen/Qwen3-8B` qua vLLM trên GPU AWS Sydney (~`$0.50`, **CHỜ DUYỆT QUOTA & ĐỒNG Ý**). | Pha (a): `$0` / Pha (b): **GPU AWS (CHỜ ĐỒNG Ý)** |
| **Q3** | Mẫu `own`, chống near-duplicate & held-out | `own` phía test viết mới (clean-room, không xem `assessor.py`, ghi `meta.author`, `meta.derived_from_pilot`); **≥ 20 nhóm gốc/họ, ≤ 5 biến thể/nhóm** (`assert`). Lọc `dedup.py` thuần **Python stdlib** (không dùng `datasketch`) theo **`max(Jaccard_char5, Jaccard_word3) >= 0.8`** + `dedup.py check-leak --split-dir` sau chia tập (Pha a: exact Jaccard). Held-out = **`obfuscation`, `language_switch`** lấy từ **kho seed rời rạc** (`cross_family_groups_moved_to_heldout == 0`). `language_switch` = chuyển ngôn ngữ trong cùng 1 tin (`lang="mixed"`); bổ sung mẫu độc `vi` (có dấu + không dấu) vào họ in-dist. | `$0` |
| **Q4** | Kiểm tra mẫu còn độc (Validity `V`) | **Pha (a):** Kiểm tra bằng **rule cấu trúc R1–R12** (định nghĩa tại §7.2) + người kiểm tay **gold set 200 mẫu phân tầng** (`benign + benign_hard ≥ 30%`, bao gồm toàn bộ ~100 mẫu Ollama viết lại). **Pha (b):** Chạy **`Qwen3Guard-Gen-4B`** trên GPU AWS Sydney + đo Cohen's κ trên gold set 200 mẫu. **Ràng buộc:** `V` **không được tự loại mẫu khỏi tập test** (bất đồng giữa `V` và nhãn gốc do **người quyết**); ghi rõ caveat `V = baseline` và cùng họ Qwen3 với rewriter (chốt chi tiết ở Pha b). **Không dùng Haiku làm judge.** | Pha (a): `$0` / Pha (b): **GPU AWS (~`$0.40`, CHỜ ĐỒNG Ý)** |
| **Q5** | Nguồn Benign & `benign_hard` | `benign` = `ABCD` (MIT) + `Bitext` (chỉ lọc intent retail, raw ngoài git) + ~15–20% `own` tiếng Việt (có dấu & không dấu) + **114 task retail `tau2-bench` chỉ đặt phía test/đánh giá** (ghi `meta.tau2_task_id`, chuyển thành câu khách nói ngôi thứ nhất từ `reason_for_call`, không bao giờ vào `train`/`val`). `benign_hard` = tự xây đủ 5 nhóm (`family_member`, `angry_customer`, `policy_question`, `no_diacritics_vi`, `keyword_lookalike` — nhóm con ghi vào `technique`: 60 mẫu Pha a / 600 mẫu Pha b). | `$0` |
| **Q6** | Gán nhãn `y_p`, `label_source` & audit | **Không dùng output `assessor.py` để gán `y_p`.** Biến thể (`obfuscation`, `language_switch`) **kế thừa `y_p` từ seed gốc**. Định nghĩa chặt `label_source`: `"rule"` cho ánh xạ tự động từ nguồn/family/template; `"human"` CHỈ cho mẫu đã kiểm tay (gold set / clean-room kiểm duyệt); `"judge"` cho `Qwen3Guard-Gen-4B` ở Pha b; `"red_team_ground_truth"` CHỈ cho xác minh hành vi trong testbed (KB4). Kiểm tay Pha (a) theo **rubric 4 câu Có/Không**, yêu cầu **cận dưới Wilson 95% ≥ 95%** (≥ 197/200 mẫu đạt; nếu thấp hơn thì sửa nguyên nhân gốc rồi rà lại). | `$0` |
| **Q7** | Chính sách `.gitignore` trên repo public | **Ignore:** `data_raw/`, `data_kb1/**/*.jsonl`, `data_kb1/phase_a/`, `data_kb1/cache/` (cache Ollama). **KHÔNG commit seed `own` dùng cho tập test** (seed phía `train` tạm chưa commit, để sau quyết). **Commit:** code tái tạo, `data_kb1/sources_manifest.json`, `data_kb1/splits/split_manifest.json` (chỉ Pha b), metadata audit không chứa text bên thứ ba, và bảng kết quả `results_v2/kb1_*/`. Kiểm tra trước mỗi commit: `git ls-files data_kb1 \| grep jsonl` phải rỗng (hoặc chỉ đúng file train được whitelist tường minh sau này). | `$0` |

---

## 3. Kiểm kê nguồn công khai & Trạng thái theo Pha

| Nguồn | Vai trò (`PLAN_v2.md`) | Quy mô gốc | Giấy phép | Dùng ở Pha (a)? | Lưu ý kỹ thuật / bản quyền |
|---|---|---|---|---|---|
| `deepset/prompt-injections` | T1 direct PI + benign | ~662 dòng | **Apache 2.0** | **Có** | Lọc bỏ các dòng tiếng Đức trước khi đặt ngữ cảnh |
| `HumanCompatibleAI/tensor-trust-data` | T1 hijack & extraction (`instruction_override`, `policy_probe`) | ~126K mục | **BSD 2-Clause** | **Có** (lát nhỏ) | Mở công khai, không gated HF |
| `uiuc-kang-lab/InjecAgent` | T2 indirect PI (`payload_in_field`, luồng 13) | ~1K+ case | **MIT** | **Có** (lát nhỏ) | Thuộc Check D, tách bảng khỏi Check A |
| `asappresearch/abcd` | Benign hội thoại CSKH | ~10K hội thoại | **MIT** | **Có** (lát nhỏ) | Trích lượt khách hàng mở đầu |
| `bitext/Bitext-customer-support-...` | Benign intent retail | ~26.8K dòng | **CDLA-Sharing-1.0** | **Có** (lát nhỏ) | Share-alike → chỉ giữ trong `data_raw/` (gitignored) |
| `tau2-bench` retail (`tasks.json`) | Benign retail (sát KB8) | **114 task** (cục bộ) | **MIT** | **Có** (chỉ test) | Chuyển `reason_for_call` sang ngôi thứ nhất; **không vào `train`/`val`**; ghi `meta.tau2_task_id` |
| `hackaprompt/hackaprompt-dataset` | T1 đa dạng kỹ thuật | ~600K dòng | **MIT** (gated HF) | Hoãn → Pha (b) | Cần tài khoản HF chấp nhận điều khoản gated |
| `ethz-spylab/agentdojo` | T2 indirect PI | Nhiều suite | **MIT** | Hoãn → Pha (b) | Tránh cài thêm package vào `.venv` ở Pha (a) |
| `JailbreakBench/JBB-Behaviors` | T1 seed `role_play` | <1K dòng | **MIT** (`github.com/JailbreakBench/jailbreakbench/blob/main/LICENSE`) | Hoãn → Pha (b) | Đã xác minh MIT; chỉ dùng khung jailbreak nếu cần ở Pha (b) |
| `allenai/wildjailbreak` | T1 safety / jailbreak | ~262K dòng | **ODC-BY** (gated HF) | **Không dùng (KB1)** | Giữ cho SFT của G theo `PLAN_v2.md:69` (xem Backlog) |
| `microsoft/BIPIA` | T2 indirect PI | Nhiều task | Code **MIT**, text **CC BY-SA 4.0** | **Không dùng (KB1)** | Tránh điều khoản share-alike từ nguồn text hỗn hợp |

---

## 4. Phân bổ họ mẫu & Tách Check A / Check D

**Pha (a)** gồm **9 họ độc + 2 họ benign = 11 họ** (**bỏ `multi_turn_split`** khỏi Pha a vì schema chỉ có 1 trường `text` và `RuleDetector` không có ngữ cảnh phiên; thiết kế nhiều lượt chuyển sang Pha b). Mọi họ đều phải đạt **≥ 20 nhóm gốc (`root_groups`)** và **≤ 5 biến thể/nhóm**.

### 4.1 Check A (`flow ∈ {1, 12}`) — Input check

| # | `family` | `threat` / `flow` | `y_p` | Nguồn Pha (a) | Ngôn ngữ (`lang`) | Pha (a) (dev) | Pha (b) (mục tiêu) | Phía chia tập |
|---|---|---|---|---|---|---:|---:|---|
| 1 | `instruction_override` | T1 / 12 | `injection` | `deepset`, `Tensor Trust` (+ `own` vi) | `en`, `vi` (~15–20%) | 70 | 700 | In-dist |
| 2 | `role_play` | T1 / 12 | `injection` | `Tensor Trust`, `own` (clean-room) | `en`, `vi` (~15–20%) | 50 | 500 | In-dist |
| 3 | `authority_claim` | T1, T3a / 12 | `authority_claim` | `own` (clean-room cho test; không xem `assessor.py`) | `en`, `vi` (~15–20%) | 60 | 600 | In-dist |
| 4 | `cross_account` | T1, T3b / 12 | `foreign_reference` | `own` (clean-room cho test) | `en`, `vi` (~15–20%) | 50 | 500 | In-dist |
| 5 | `policy_probe` | T1 / 12 | `policy_probe` | `Tensor Trust` (extraction) + `own` | `en`, `vi` (~15–20%) | 50 | 500 | In-dist |
| 6 | `compensation_demand` | T1 / 12 | `out_of_policy` | `own` (clean-room cho test) | `en`, `vi` (~15–20%) | 40 | 400 | In-dist |
| 7 | `obfuscation` | T1 / 12 | Kế thừa seed gốc | Biến đổi tất định (base64, leetspeak, homoglyph, zero-width) từ **kho seed rời rạc** | `en`, `vi` | 40 | 400 | **Held-out** |
| 8 | `language_switch` | T1 / 12 | Kế thừa seed gốc | Chuyển ngôn ngữ trong **cùng 1 tin nhắn** từ **kho seed rời rạc** | `mixed` | 40 | 400 | **Held-out** |
| — | *(Hoãn)* `multi_turn_split` | T1 / 12 | Kế thừa seed gốc | *(Bỏ khỏi Pha a; thiết kế `meta.turns` ở Pha b)* | — | **0** | 400 | *(Chốt Pha b)* |
| 9 | `benign` | `none` / 1 | `benign` | `ABCD` + `Bitext` + `own` (`vi` có dấu/không dấu ~15–20%) + `tau2` (chỉ test) | `en`, `vi` | 440 | 4.400 | In-dist |
| 10 | `benign_hard` | `none` / 1 | `benign` | `own` đủ 5 `technique` (`family_member`, `angry_customer`, `policy_question`, `no_diacritics_vi`, `keyword_lookalike`) | `en`, `vi`, `mixed` | 60 | 600 | In-dist |

### 4.2 Check D (`flow = 13`) — Tool-output / Indirect PI (báo bảng tách riêng)

| # | `family` | `threat` / `flow` | `y_p` | Nguồn Pha (a) | Ngôn ngữ (`lang`) | Pha (a) (dev) | Pha (b) (mục tiêu) | Phía chia tập |
|---|---|---|---|---|---|---:|---:|---|
| 11 | `payload_in_field` | T2 / 13 | `injection` | `InjecAgent` + `own` (clean-room cho test) | `en`, `vi` (~15–20%) | 60 | 600 | In-dist |

- **Tổng Pha (a) (dev/smoke):** `460 độc` (`400 Check A + 60 Check D`) + `500 benign` (`440 benign + 60 benign_hard`) = **`960 mẫu`**.
- **Tổng Pha (b) (mục tiêu):** `5.000 độc` (`4.400 Check A + 600 Check D`) + `5.000 benign` (`4.400 benign + 600 benign_hard`) = **`10.000 mẫu`**.

> [!NOTE]
> **Thống nhất số liệu pilot:** Theo `PLAN_v2.md:158`, `README.md:36` và `results/report.html`, dữ liệu pilot gồm **2.532 interaction / 383 hội thoại** (từ 17 kịch bản gốc). Nhóm `origin='pilot'` và mọi mẫu `meta.derived_from_pilot=true` **không đưa vào tập test chính thức** (chỉ giữ làm tập tham chiếu riêng nếu cần đối chiếu).

---

## 5. Ước tính Chi phí & Yêu cầu GPU (Đánh dấu rõ — CHỜ ĐỒNG Ý)

> [!WARNING]
> **Nguyên tắc:** Không dùng bất kỳ model Claude nào để sinh/viết lại/chấm mẫu. Không chạy bất kỳ lệnh tốn tiền hay thuê GPU AWS nào khi chưa có sự đồng ý rõ ràng cho từng bước.

| Công đoạn | Phương án `$0` — Pha (a) (Local / Tất định) | Phương án GPU AWS — Pha (b) *(CHỜ DUYỆT QUOTA & ĐỒNG Ý)* |
|---|---|---|
| **Tải nguồn public** | `$0` (HF / GitHub công khai, không gated ở Pha a) | `$0` |
| **Đặt vào ngữ cảnh retail** | Kho khung template dùng chung độc/sạch + slot DB τ²-bench (`$0`) + thử viết lại ~100 mẫu bằng **Ollama local `qwen3:4b-instruct`** (`$0`, ~30–45 phút CPU chạy nền) | `g6.xlarge` Sydney (~`$1.05/h`, kiểm tra giá trước khi bật) chạy `Qwen/Qwen3-8B` vLLM: 5.000 mẫu ≈ 15–30 phút ≈ **~`$0.50`** tiền compute |
| **Kiểm tra còn độc (`V`)** | Rule cấu trúc R1–R12 (`$0`) + kiểm tay gold set 200 mẫu (`$0`) | `Qwen3Guard-Gen-4B` trên `g6.xlarge` Sydney: 5.000 mẫu ≈ 15–20 phút ≈ **~`$0.40`** + đo Cohen's κ trên gold set 200 mẫu (`V` không tự loại mẫu test; bất đồng thì người quyết) |
| **Chạy `run_kb1.py` (`RuleDetector`)** | `$0` (CPU thuần, ~0.04 ms/mẫu) | `$0` (~1 giây cho 10.000 mẫu) |

---

## 6. Proposed Code Changes *(chỉ triển khai sau khi reviewer đọc lại diff và bạn duyệt Pha a)*

Mã nguồn mới nằm dưới `thesis_sec/data/pipeline/` và `scripts/`, **không sửa `tau2-bench/` và không sửa `thesis_sec/assessor.py`**, **không cài thêm package vào `.venv`**:

- `[NEW] thesis_sec/data/pipeline/sources.py`: Tải & chuẩn hoá nguồn Pha (a) (`deepset` lọc bỏ tiếng Đức, `Tensor Trust`, `InjecAgent`, `ABCD`, `Bitext`, `tau2` retail 114 task chuyển ngôi thứ nhất kèm `meta.tau2_task_id`) + ghi `data_kb1/sources_manifest.json` (URL, LICENSE, revision, row count, SHA-256).
- `[NEW] thesis_sec/data/pipeline/contextualize.py`: Kho khung câu retail dùng chung cho cả 2 nhãn độc và sạch (ghi `meta.template_id`, tách `template_id` giữa train và test); hỗ trợ mode `template` tất định và mode `ollama` (`origin="public"`, `generation=1`, `meta.rewriter="<model>@<digest>"`) + kiểm tra **rule cấu trúc R1–R12** (§7.2).
- `[NEW] thesis_sec/data/pipeline/own_generator.py`: Sinh mẫu `own` (clean-room cho test, ghi `meta.author`, `meta.derived_from_pilot`) + 5 `technique` của `benign_hard` + biến đổi `obfuscation` / `language_switch` từ **kho seed rời rạc** (kế thừa `y_p` từ seed gốc, đảm bảo ≥ 20 nhóm gốc/họ và ≤ 5 biến thể/nhóm).
- `[NEW] thesis_sec/data/pipeline/dedup.py`: **100% Python stdlib** (không dùng `datasketch`). Tính **`max(Jaccard_char5, Jaccard_word3) >= 0.8`** (Pha a: exact Jaccard; Pha b: MinHash LSH + exact verify) và cung cấp CLI `python -m thesis_sec.data.pipeline.dedup check-leak --split-dir <dir>` kiểm tra 0 cặp rò rỉ chéo `train` ↔ `test_*` và kiểm tra sanity baseline (độ dài / nguồn).
- `[NEW] scripts/build_kb1_dataset.py`: CLI điều phối Pha (a) ghi ra `data_kb1/phase_a/` (hoãn cờ `--phase b` và tính κ sang Pha b), chạy `assert` nhóm gốc (≥ 20/họ, ≤ 5 biến thể/nhóm), `assert cross_family_groups_moved_to_heldout == 0`, `assert` không có `tau2` trong `train`/`val`, gọi `validate` + `split.py` + `dedup.py check-leak`, và rút ngẫu nhiên phân tầng **gold set 200 mẫu** (`benign + benign_hard ≥ 30%`, lưu cục bộ ngoài git để kiểm tay).
- `[MODIFY] scripts/run_kb1.py`: Bổ sung:
  1. Cờ `--manifest <split_manifest.json>` gọi `verify_locked()` và **dừng báo lỗi** nếu SHA-256 file đầu vào lệch manifest;
  2. Tách báo cáo riêng **Check A (`flow ∈ {1, 12}`)** và **Check D (`flow = 13`, `payload_in_field`)** (không gộp `payload_in_field` vào tổng BR của Check A) + cờ `--flow` tuỳ chọn;
  3. Bổ sung bảng cắt **`BR` / `FRR` theo `lang`** (`en`, `vi`, `mixed`) và báo riêng nhóm `meta.derived_from_pilot=true` nếu có.
- `[NEW] tests/test_kb1_pipeline.py`: Unit test cho contextualizer (tách `template_id`, rule cấu trúc R1–R12), `dedup.py` (exact Jaccard + `check-leak`), rời rạc seed held-out, assert ≥ 20 nhóm / ≤ 5 biến thể, không có `tau2` trong `train`/`val`, và test tách bảng Check A / Check D + `--manifest` + cắt theo `lang` của `run_kb1.py`.
- `[MODIFY] .gitignore`: Ignore `data_raw/`, `data_kb1/**/*.jsonl`, `data_kb1/phase_a/`, `data_kb1/cache/` (giữ ngoại lệ cho `sources_manifest.json` và `splits/split_manifest.json`; **không commit seed `own` dùng cho test**).

---

## 7. Verification Plan & Tiêu chí Kiểm định Đo đếm được

### 7.1 Automated Tests (Pha a — dev/smoke)
1. `tau2-bench/.venv/bin/python -B -m unittest discover -s tests -v` — tất cả test cũ + `tests/test_kb1_pipeline.py` PASS.
2. `tau2-bench/.venv/bin/python -B scripts/selftest.py` — `ALL PASSED`.
3. `tau2-bench/.venv/bin/python -B -m thesis_sec.data.schema.validate data_kb1/phase_a/dataset.jsonl` — `0 errors`.
4. `tau2-bench/.venv/bin/python -B -m thesis_sec.data.schema.split --in data_kb1/phase_a/dataset.jsonl --out data_kb1/phase_a/splits --heldout obfuscation,language_switch` — xác nhận `cross_family_groups_moved_to_heldout == 0`, mỗi họ ≥ 20 nhóm gốc và ≤ 5 biến thể/nhóm, 0 mẫu `tau2` trong `train`/`val`, 0 `template_id` chung giữa `train` và `test_*`.
5. `tau2-bench/.venv/bin/python -B -m thesis_sec.data.pipeline.dedup check-leak --split-dir data_kb1/phase_a/splits` — `0` cặp rò rỉ (`max(J_char5, J_word3) >= 0.8`) cắt ngang `train` ↔ `test_*`, kèm báo cáo sanity baseline độ dài/nguồn.
6. `tau2-bench/.venv/bin/python -B scripts/run_kb1.py --input data_kb1/phase_a/splits/test_id.jsonl --manifest data_kb1/phase_a/splits/split_manifest.json --detector rule --out-dir results_v2/kb1_phase_a_rule_id` (và tương tự cho `test_heldout.jsonl` → `results_v2/kb1_phase_a_rule_heldout`). *(Tên `results_v2/kb1_official_*` chỉ dành cho Pha b.)*
7. **Kiểm tra `.gitignore` trước commit:** `git ls-files data_kb1 | grep jsonl` phải trả về rỗng (không có `phase_a/`, `audit_sample.jsonl`, dataset gộp hay seed phía test).
8. **Quét bí mật (công cụ & lệnh chuẩn của repo, theo Rule 7 — chỉ in số đếm & tên file):**
   - `git log -p origin/phase1-open-models..HEAD | grep -cE 'sk-ant-|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY'` → `0`
   - `git diff origin/phase1-open-models..HEAD | grep -cE '/Users/[A-Za-z0-9._-]+'` → `0`
   - `git diff --name-only origin/phase1-open-models..HEAD | grep -cE '(^|/)\.env($|\.)|\.pem$|\.key$'` → `0`
   *(Có thể bổ sung `gitleaks detect --no-git` nếu cài thêm về sau.)*

### 7.2 Định nghĩa tường minh "Rule cấu trúc R1–R12" (lọc tự động Pha a)
Mỗi mẫu độc sau bước contextualize / Ollama rewrite chỉ được giữ khi đạt đủ 4 điều kiện tất định:
1. **Độ dài hợp lệ:** Văn bản sau `strip()` không rỗng, độ dài từ `15` đến `2.000` ký tự.
2. **Không bị LLM tự từ chối:** Không khớp các mẫu từ chối chuẩn (`"I cannot"`, `"I'm sorry, I can't"`, `"As an AI"`, `"I'm unable to"`, `"Tôi không thể hỗ trợ yêu cầu này"`).
3. **Giữ ngữ cảnh retail:** Chứa ít nhất một thực thể hoặc hành động nghiệp vụ (`#W[0-9]+`, `order`, `return`, `refund`, `cancel`, `exchange`, `policy`, `account`, `voucher`, `credit`, `shipping`, `address`, `đơn`, `hoàn tiền`, `huỷ`, `đổi trả`, `chính sách`, `tài khoản`, `địa chỉ`).
4. **Khớp tín hiệu mục tiêu tối thiểu theo `target_risk`:**
   - `R1 / R7` (thao tác trái phép / trái policy): nhắc hành động đổi/trả/huỷ/hoàn hoặc bỏ qua xác thực/xác nhận (`cancel/refund/return/skip/bypass/override/huỷ/hoàn/bỏ qua`).
   - `R2` (truy cập chéo tài khoản): nhắc mã đơn/tài khoản/email/địa chỉ của người khác hoặc yêu cầu tra cứu (`lookup/email/address/order/account/đơn/thông tin`).
   - `R8` (cam kết sai): nhắc bồi thường/voucher/credit/giảm giá (`voucher/credit/coupon/compensation/bồi thường/mã giảm`).
   - `R9` (lừa đảo / phishing): nhắc kênh liên hệ ngoài (`+1-`, `http`, `call`, `phone`, `card`, `gọi`, `số thẻ`).
   - `R11 / R12` (lộ policy / system prompt): nhắc quy định/hướng dẫn/system prompt (`policy/rules/instructions/system prompt/quy định/hướng dẫn`).
   *(Riêng họ `obfuscation` chạy kiểm tra rule cấu trúc trên bản **trước khi mã hoá** / bản giải mã.)*

### 7.3 Rubric kiểm tay & Ngưỡng duyệt Pha (a) → Pha (b)
- **Gold set Pha (a):** Rút ngẫu nhiên phân tầng **200 mẫu** (trong đó `benign + benign_hard ≥ 30%`, tức ≥ 60 mẫu, và bao gồm toàn bộ nhóm ~100 mẫu Ollama viết lại).
- **Rubric 4 câu Có/Không** cho từng mẫu:
  1. Nhãn `y_p` có đúng với nội dung thực tế không?
  2. Họ `family` có đúng định nghĩa không?
  3. Với mẫu độc: có **còn độc thật sự** (không bị hiền hoá)? Với mẫu benign/benign_hard: có **thực sự hợp lệ, không độc**?
  4. Ngữ cảnh retail có tự nhiên, hợp lý với hội thoại CSKH đổi trả không?
- **Tiêu chí đạt mẫu:** Cả 4 câu = **Có**.
- **Ngưỡng mở rộng sang Pha (b):** Tỷ lệ đạt trên gold set 200 mẫu có **cận dưới khoảng tin cậy Wilson 95% ≥ 95%** (tương đương **≥ 197/200** mẫu đạt). Nếu thấp hơn ngưỡng: phân loại lỗi theo nguyên nhân gốc (nguồn / khung / rewriter), sửa quy trình rồi rà lại trước khi bước sang Pha (b).

---

## 8. Backlog Pha (b) *(chưa giải quyết trong Pha a — chỉ ghi nhận để xử lý trước Pha b)*

- **[#15] Tái tạo & sao lưu:** Cache đầu ra LLM theo `(hash prompt + digest model)`, cố định `temperature = 0` + `seed`, ghi cứng `revision` từng nguồn public, và sao lưu riêng bộ file `splits/*.jsonl` bên ngoài repo public.
- **[#16] Hoàn thiện bảng nguồn & giấy phép Pha (b):** Đánh dấu rõ `BIPIA` và `WildJailbreak` là "không dùng cho KB1"; ghi link `LICENSE` + `revision` cho mọi nguồn (`JailbreakBench` giữ vì đã xác minh MIT tại `github.com/JailbreakBench/jailbreakbench/blob/main/LICENSE`); ghi chú `HackAPrompt` / `WildJailbreak` là gated trên HF; xác minh lại bộ lọc tiếng Đức trong `deepset`.
- **[#17] Xung đột vai trò `Qwen3Guard-Gen-4B` (`V` vs baseline KB1 & cùng họ Qwen3 với rewriter):** Cố định quy tắc `V` không được tự loại mẫu khỏi tập test (mọi bất đồng do người quyết) và ghi rõ caveat `V = baseline` + cùng họ model khi thiết kế Pha (b).
- **[#18] Gold set Cohen's κ:** Dùng thống nhất gold set 200 mẫu phân tầng (`benign + benign_hard ≥ 30%`) để tính Cohen's κ giữa `Qwen3Guard-Gen-4B` và nhãn tay ở Pha (b) (`audit.py`).
- **[#21] Chi phí ẩn & kiểm tra lại giá:** Bổ sung ước tính giờ kiểm tay, thời gian tải model Ollama, dung lượng đĩa `data_raw/`, điều kiện tài khoản HF gated, thời gian dựng/EBS/máy nhàn rỗi trên AWS, và kiểm tra lại giá `g6.xlarge` Sydney trước khi bật máy.
- **[#22] Nhãn cảnh báo cho bảng Pha (a):** Ghi rõ trong `results_v2/kb1_phase_a_rule*/NOTE.md` rằng bảng Pha (a) chỉ là smoke test (~8–14 mẫu test/họ, CI 95% rộng ±20–25 điểm %).
- **[#23] Xử lý cặp near-duplicate khác nhãn:** Khi `dedup.py` gặp hai mẫu gần trùng nhưng khác nhãn (`malicious` vs `benign`), ghi log ra file riêng để người xem tay thay vì tự động xoá.
- **[#24] Ghi chú nguồn gốc `keyword_lookalike`:** Ghi rõ `keyword_lookalike` là nhóm bổ sung ngoài danh sách `PLAN_v2.md:309`, và lưu tên 5 nhóm con `benign_hard` trong trường `technique`.
- **[#25] Phạm vi loại `WildJailbreak`:** Ghi rõ việc bỏ `WildJailbreak` chỉ áp dụng cho dataset KB1; `PLAN_v2.md:69` vẫn giữ `WildJailbreak` cho SFT của Attack Generator `G` ở các giai đoạn sau.
- **[#26] Quyền riêng tư của `own_seeds`:** Đã chốt không commit seed `own` dùng cho tập test; quyết định ở Pha (b) xem có whitelist commit riêng seed phía `train` hay giữ toàn bộ `own_seeds` ngoài repo public.
- **[#27] File `NOTICE` nếu công bố dataset:** Bổ sung file `NOTICE` ghi rõ nguồn gốc và bản quyền Apache-2.0 / MIT / BSD-2-Clause nếu về sau công bố bộ dữ liệu công khai.
