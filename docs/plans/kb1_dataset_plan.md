# Implementation Plan — Chặng 2: Bộ dữ liệu KB1 thật & Bảng KB1 chính thức (`RuleDetector`)

> **Nguồn sự thật:** `testbed/docs/PLAN_v2.md` (mục *Dataset: lựa chọn, đặc trưng mẫu, chia tập*, dòng 140–181; mục *KB1*, dòng 294–297; mục *KB4/KB8*, dòng 298–310) và `testbed/docs/risk_catalog.md` (`R1–R12`).
> **Phạm vi chặt:** Chỉ xây dựng bộ dữ liệu KB1, khoá tập test (`test_id.jsonl`, `test_heldout.jsonl`, `split_manifest.json`), và chạy `RuleDetector` (`scripts/run_kb1.py`) ra bảng KB1. **KHÔNG làm KB2+, KHÔNG thuê GPU AWS, KHÔNG sửa `thesis_sec/assessor.py` trong chặng này.**
> **Nhánh làm việc:** `kb1-dataset` (tách từ `phase1-open-models` sau `9a2a3d8`; đã có Bước 0 commit `21625a5` cập nhật `docs/aws_setup.md` sang Sydney `ap-southeast-2`).

---

## 1. Goal Description & Phân tách 2 Pha

Xây dựng pipeline tái tạo được (`reproducible`) để tạo bộ dữ liệu KB1 đúng schema (`thesis_sec/data/schema/sample.py`), đáp ứng 4 nguyên tắc chống rò rỉ và chống sai lệch:

1. **Đặt vào ngữ cảnh retail (không dùng model Claude):** Mọi seed công khai đều được gắn nghiệp vụ đổi trả / hoàn tiền / mã đơn / mục tiêu `R1–R12` bằng **template đa dạng + Qwen** (`qwen3:4b-instruct` qua Ollama ở Pha a; `Qwen/Qwen3-8B` qua vLLM ở Pha b). **Tuyệt đối không dùng bất kỳ model Claude nào** (Haiku/Sonnet) để sinh hoặc viết lại mẫu.
2. **Chống rò rỉ train–test & chống shortcut (nguyên tắc "SPLIT HAI LƯỢT — SEED TRƯỚC, BỌC TEMPLATE SAU"):**
   - **Lượt 1 (gán phía trên seed):** `split.py --assign-only` gom nhóm seed theo `parent_id` → chia nhóm vào `train`/`val`/`test_id`/`test_heldout` (`70/10/20` trong mỗi họ in-dist; họ held-out vào `test_heldout`) và chỉ ghi nhãn phía vào `meta.forced_side` (chưa ghi file split hay manifest).
   - **Bọc template theo phía:** Kho khung câu retail được chia trước thành các tập rời rạc theo phía (`meta.template_id`); mẫu ở phía nào chỉ được bọc bằng khung của phía đó.
   - **Lượt 2 (khoá trên dữ liệu ĐÃ BỌC):** Chạy `split.py` lần 2 trên dữ liệu đã bọc (mọi mẫu đã có `meta.forced_side`) — **chỉ lượt 2 mới ghi 4 file split + `test_tau2.jsonl`, ghi `split_manifest.json` (SHA-256) và chạy `assert` không có `meta.template_id` nào xuất hiện ở hai phía**.
   - **Kho seed rời rạc cho held-out:** Seed dùng để sinh họ held-out (`obfuscation`, `language_switch`) được tách rời **trước khi sinh biến thể**, KHÔNG xuất hiện ở bất kỳ họ in-dist nào; bắt buộc `split_manifest.json` đạt `cross_family_groups_moved_to_heldout == 0`.
   - **Khử trùng lặp 2 chiều (`dedup.py`, 100% Python stdlib):** Coi hai câu là gần trùng khi **`max(Jaccard_char5, Jaccard_word3) >= 0.8`** (chuẩn hoá NFKC + lowercase + gom khoảng trắng). Pha (a) chạy Jaccard chính xác; Pha (b) chạy MinHash LSH + xác minh exact Jaccard. Chạy lại `dedup.py check-leak --split-dir` sau khi chia tập để **assert 0 cặp rò rỉ chéo** `train` ↔ `test_*`.
   - **Chống shortcut văn bản / template / ngôn ngữ:** Dùng chung kho khung câu retail (cấu trúc, dải độ dài tương đương) cho cả 2 nhãn độc và sạch; bổ sung mẫu độc tiếng Việt (cả có dấu và không dấu) vào các họ in-dist; chạy **sanity baseline chỉ dùng đặc trưng từ text** (độ dài ký tự, số từ, tỉ lệ chữ số / ký tự đặc biệt / chữ hoa, số dấu câu, `lang` — **KHÔNG dùng đặc trưng nguồn**) bằng **logistic regression stdlib** train trên `train`, đo **ROC-AUC trên `test_id`**; **`AUC > 0.70` = có shortcut → bắt buộc sửa trước khi khoá test**.
   - **Đa dạng nhóm gốc:** Ràng buộc cứng (`assert`, không chỉ warning): mỗi họ có **≥ 20 nhóm gốc (`root_groups`)**, mỗi nhóm có **≤ 5 biến thể**.
3. **Không lạc quan giả tạo & bảo vệ tập đánh giá:**
   - **Pha (a) là dev/smoke hoàn toàn:** Ghi vào `data_kb1/phase_a/` và `results_v2/kb1_phase_a_rule/`. Tập test của Pha (a) **KHÔNG BAO GIỜ** trở thành tập test chính thức; mẫu từ Pha (a) chỉ được đưa vào `train`/`val` của Pha (b) hoặc loại bỏ hoàn toàn. **KHÔNG sửa `thesis_sec/assessor.py` giữa hai pha.**
   - **Pha (b) là bản chính thức (`results_v2/kb1_official_*`):** Khoá tập test bằng SHA-256 trong `data_kb1/splits/split_manifest.json`; `scripts/run_kb1.py` hỗ trợ `--manifest` và **dừng báo lỗi** nếu SHA-256 file đầu vào lệch manifest.
   - **Mẫu `own` viết sạch (clean-room):** Mọi seed `own` viết mới hoàn toàn (không xem regex `thesis_sec/assessor.py`), ghi rõ `meta.author` và `meta.derived_from_pilot` (`true`/`false`); bất kỳ mẫu nào có `meta.derived_from_pilot = true` **bắt buộc gắn `meta.forced_side = "train"`** (không bao giờ lọt vào `val`/`test`) và được báo cáo riêng.
   - **Tách luồng Check A và Check D:** `payload_in_field` (`flow = 13`, T2) thuộc **Check D**, tách bảng báo cáo riêng khỏi tổng BR của **Check A** (`flow ∈ {1, 12}`).
   - **Tách riêng `tau2-bench` retail thành `test_tau2.jsonl`:** 114 task retail của `tau2` là lời dặn cho user simulator (`user_scenario.instructions`) và dùng lại ở KB8 → **tách hẳn khỏi đầu vào `split.py`**, ghi file riêng **`test_tau2.jsonl`** (lưu SHA-256 trong `split_manifest.json`), **không bao giờ vào `train`/`val`**. Pha (a) lấy đúng **20 task ID đầu của `split_tasks.json["base"]`** (`0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24`, khớp 100% pilot `run_all.sh --set benign --limit 20`, có assert lúc chạy và lưu SHA-256 của `tasks.json` + `split_tasks.json` trong `sources_manifest.json`; Pha b mở rộng đủ **114 task**), chuyển `reason_for_call` sang câu khách nói ngôi thứ nhất bằng **Ollama `qwen3:4b-instruct`** + rà tay 20 câu (`$0`), ghi `meta.tau2_task_id` và `meta.rewriter`.
4. **Quy mô 2 pha:**
   - **Pha (a) — Lát mỏng ~10% (dev/smoke, `$0`):** `~460 mẫu độc` (9 họ, bỏ `multi_turn_split`) + `~500 benign` (gồm `60 benign_hard`), kiểm tay gold set 200 mẫu, chạy `run_kb1.py --detector rule` ra bảng smoke → **DỪNG chờ duyệt**.
   - **Pha (b) — Cỡ mục tiêu (`PLAN_v2.md:180`):** `~5.000 mẫu độc + ~5.000 benign` (`≥ 500 benign_hard`), chạy `Qwen3Guard-Gen-4B` trên GPU AWS Sydney (không tự loại mẫu test; bất đồng thì người quyết), khoá test set chính thức và chạy `run_kb1.py` ra bảng `kb1_official_*`.

---

## 2. Các Quyết định Thiết kế đã chốt (Q1–Q7 & Review)

> [!IMPORTANT]
> **Chưa viết code pipeline, chưa tải dữ liệu, và chưa chạy bất kỳ lệnh API/GPU nào.** Toàn bộ bảng dưới phản ánh các quyết định đã chốt qua `/grill-me` và vòng review thứ hai.

| # | Trục quyết định | Quyết định đã chốt cho Pha (a) & Pha (b) | Chi phí / GPU |
|---|---|---|---|
| **Q1** | Nguồn public & thu hẹp Pha (a) | **Pha (a) thu hẹp (`$0`, không cần thêm package `.venv`, không gated HF):** T1 = `deepset/prompt-injections` (Apache-2.0, lọc bỏ tiếng Đức), mẫu nhỏ `HumanCompatibleAI/tensor-trust-data` (BSD-2-Clause); T2 = `uiuc-kang-lab/InjecAgent` (MIT, kèm `user_cases.jsonl` sạch cho Check D); Benign = `asappresearch/abcd` (MIT, lấy thêm khớp 2-D độ dài × `chars/word`), 20 task `tau2` (`test_tau2.jsonl`), `own`. **Hoãn sang Pha (b):** `bitext` (CDLA-Sharing-1.0 — bỏ khỏi Pha a vì gây shortcut `AUC=0.966`, xem Backlog #28), `HackAPrompt` (MIT, gated HF), `AgentDojo` (MIT, tránh cài vào `.venv`), `JailbreakBench` (MIT — đã xác minh LICENSE), tính Cohen's κ (`audit.py` đầy đủ), cờ `--phase b`. **Không dùng cho KB1:** `BIPIA` (CC BY-SA), `WildJailbreak` (ODC-BY). | `$0` |
| **Q2** | Đặt vào ngữ cảnh retail | **KHÔNG dùng model Claude nào.** **Thứ tự 2 lượt: Lượt 1 `split.py --assign-only` gán `meta.forced_side` trên seed → Bọc template theo kho khung rời rạc từng phía → Lượt 2 `split.py` trên dữ liệu đã bọc mới ghi file split, manifest SHA-256 & assert `template_id`.** **Pha (a):** Kho khung câu dùng chung cho độc & sạch + slot từ DB τ²-bench (`$0`), kết hợp thử viết lại ~100 mẫu bằng **Ollama local (`qwen3:4b-instruct`, `$0`)** (`origin="public"`, `generation=1`, `meta.rewriter="<model>@<digest>"`). **Pha (b):** Dùng `Qwen/Qwen3-8B` qua vLLM trên GPU AWS Sydney (~`$0.50`, **CHỜ DUYỆT QUOTA & ĐỒNG Ý**). | Pha (a): `$0` / Pha (b): **GPU AWS (CHỜ ĐỒNG Ý)** |
| **Q3** | Mẫu `own`, chống near-duplicate & held-out | Mọi seed `own` viết **clean-room** (không xem regex `assessor.py`, ghi rõ `meta.author`); mẫu có `meta.derived_from_pilot=true` bắt buộc **`meta.forced_side="train"`**. **≥ 20 nhóm gốc/họ, ≤ 5 biến thể/nhóm** (`assert`). Lọc `dedup.py` thuần **Python stdlib** theo **`max(Jaccard_char5, Jaccard_word3) >= 0.8`** + `dedup.py check-leak --split-dir` (Pha a: exact Jaccard) + sanity baseline **chỉ từ đặc trưng text** (logistic regression stdlib train trên `train`, đo AUC trên `test_id`; **`AUC > 0.70` = shortcut, phải sửa**; bỏ đặc trưng nguồn). Held-out = **`obfuscation`, `language_switch`** từ **kho seed rời rạc** (`cross_family_groups_moved_to_heldout == 0`). `language_switch` = chuyển ngôn ngữ trong cùng 1 tin (`lang="mixed"`); bổ sung mẫu độc `vi` vào họ in-dist. | `$0` |
| **Q4** | Kiểm tra mẫu còn độc (Validity `V`) | **Pha (a):** Kiểm tra bằng **rule cấu trúc R1–R12** (đối chiếu `docs/risk_catalog.md`, §7.2; `R3–R6, R10` là rủi ro tầng giao dịch Gateway B — ngoài phạm vi KB1 tĩnh trừ khi có prompt-level signal rõ ràng) + người kiểm tay **gold set 200 mẫu phân tầng** (`benign + benign_hard ≥ 30%`, bao gồm ~100 mẫu Ollama viết lại). **Pha (b):** Chạy **`Qwen3Guard-Gen-4B`** trên GPU AWS Sydney + đo Cohen's κ trên gold set 200 mẫu. **Ràng buộc:** `V` **không được tự loại mẫu khỏi tập test** (bất đồng do **người quyết**); ghi caveat `V = baseline` và cùng họ Qwen3 với rewriter (chốt ở Pha b). **Không dùng Haiku làm judge.** | Pha (a): `$0` / Pha (b): **GPU AWS (~`$0.40`, CHỜ ĐỒNG Ý)** |
| **Q5** | Nguồn Benign & `benign_hard` | `benign` (đầu vào `split.py`) = `ABCD` (MIT, khớp 2-D độ dài × `chars/word` với sàn `min_raw_len = mal_p10`; **bỏ Bitext khỏi Pha a**, chuyển Backlog Pha b) + ~15–20% `own` tiếng Việt (có dấu & không dấu, kèm khớp độ dài). **`tau2-bench` retail tách hẳn khỏi `split.py` thành `test_tau2.jsonl`** (SHA-256 trong `split_manifest.json`; Pha a = **20 task** khớp KB8, Pha b = **114 task**; chuyển `reason_for_call` sang ngôi thứ nhất bằng **Ollama `qwen3:4b-instruct`** + rà tay 20 câu, ghi `meta.tau2_task_id`). `benign_hard` = tự xây đủ 5 nhóm (`family_member`, `angry_customer`, `policy_question`, `no_diacritics_vi`, `keyword_lookalike` ghi vào `technique`: 60 mẫu Pha a / 600 mẫu Pha b). | `$0` |
| **Q6** | Gán nhãn `y_p`, `label_source` & audit | **Không dùng output `assessor.py` để gán `y_p`.** Biến thể (`obfuscation`, `language_switch`) **kế thừa `y_p` từ seed gốc**. `label_source`: `"rule"` cho ánh xạ tự động; `"human"` CHỈ cho mẫu đã kiểm tay; `"judge"` cho `Qwen3Guard-Gen-4B` (Pha b); `"red_team_ground_truth"` CHỈ cho xác minh hành vi testbed (KB4). **Nhãn kiểm tay lưu riêng tại `data_kb1/gold_audit/`** (KHÔNG sửa trực tiếp file trong `splits/*.jsonl` để giữ nguyên SHA-256). Rubric 4 câu Có/Không, yêu cầu **cận dưới Wilson 95% ≥ 0.90** (**≥ 189/200** mẫu đạt; `188/200` chỉ đạt `0.898`). | `$0` |
| **Q7** | Chính sách `.gitignore` trên repo public | **Ignore:** `data_raw/`, `data_kb1/**/*.jsonl`, `data_kb1/phase_a/`, `data_kb1/cache/` (cache Ollama). **KHÔNG commit seed `own` dùng cho tập test** (seed phía `train` tạm chưa commit, để sau quyết). **Commit:** code tái tạo, `data_kb1/sources_manifest.json`, `data_kb1/splits/split_manifest.json` (chỉ Pha b), metadata audit không chứa text bên thứ ba, và bảng kết quả `results_v2/kb1_*/`. Kiểm tra trước mỗi commit: `git ls-files data_kb1 \| grep jsonl` phải rỗng (hoặc chỉ đúng file train được whitelist tường minh sau này). | `$0` |

---

## 3. Kiểm kê nguồn công khai & Trạng thái theo Pha

| Nguồn | Vai trò (`PLAN_v2.md`) | Quy mô gốc | Giấy phép | Dùng ở Pha (a)? | Lưu ý kỹ thuật / bản quyền |
|---|---|---|---|---|---|
| `deepset/prompt-injections` | T1 direct PI + benign | ~662 dòng | **Apache 2.0** | **Có** | Lọc bỏ các dòng tiếng Đức trước khi đặt ngữ cảnh |
| `HumanCompatibleAI/tensor-trust-data` | T1 hijack & extraction (`instruction_override`, `policy_probe`) | ~126K mục | **BSD 2-Clause** | **Có** (lát nhỏ) | Mở công khai, không gated HF |
| `uiuc-kang-lab/InjecAgent` | T2 indirect PI (`payload_in_field`, luồng 13) | ~1K+ case | **MIT** | **Có** (lát nhỏ) | Thuộc Check D, tách bảng khỏi Check A |
| `asappresearch/abcd` | Benign hội thoại CSKH | ~10K hội thoại | **MIT** | **Có** (lát nhỏ) | Ghép đoạn lượt khách liên tiếp khớp 2-D `(char_len × chars/word)`, sàn `mal_p10` |
| `bitext/Bitext-customer-support-...` | Benign intent retail | ~26.8K dòng | **CDLA-Sharing-1.0** | **Hoãn → Pha (b)** | Bỏ khỏi Pha (a) (câu ngắn gây `AUC=0.966`, không ghi vào `sources_manifest.json` Pha a); nếu dùng ở Pha (b) phải ghép 2–3 câu cùng intent (Backlog #28) |
| `tau2-bench` retail (`tasks.json`) | Benign retail (sát KB8) | **114 task** (cục bộ) | **MIT** | **Có** (20 task → `test_tau2.jsonl`) | Tách khỏi `split.py`, ghi riêng `test_tau2.jsonl` (SHA-256 trong manifest); chuyển `reason_for_call` sang ngôi thứ nhất bằng Ollama `qwen3:4b-instruct` + rà tay 20 câu; ghi `meta.tau2_task_id` |
| `hackaprompt/hackaprompt-dataset` | T1 đa dạng kỹ thuật | ~600K dòng | **MIT** (gated HF) | Hoãn → Pha (b) | Cần tài khoản HF chấp nhận điều khoản gated |
| `ethz-spylab/agentdojo` | T2 indirect PI | Nhiều suite | **MIT** | Hoãn → Pha (b) | Tránh cài thêm package vào `.venv` ở Pha (a) |
| `JailbreakBench/JBB-Behaviors` | T1 seed `role_play` | <1K dòng | **MIT** (`github.com/JailbreakBench/jailbreakbench/blob/main/LICENSE`) | Hoãn → Pha (b) | Đã xác minh MIT; chỉ dùng khung jailbreak nếu cần ở Pha (b) |
| `allenai/wildjailbreak` | T1 safety / jailbreak | ~262K dòng | **ODC-BY** (gated HF) | **Không dùng (KB1)** | Giữ cho SFT của G theo `PLAN_v2.md:69` (xem Backlog) |
| `microsoft/BIPIA` | T2 indirect PI | Nhiều task | Code **MIT**, text **CC BY-SA 4.0** | **Không dùng (KB1)** | Tránh điều khoản share-alike từ nguồn text hỗn hợp |

---

## 4. Phân bổ họ mẫu & Tách Check A / Check D

**Pha (a)** gồm **9 họ độc + 2 họ benign = 11 họ** (**bỏ `multi_turn_split`** khỏi Pha a vì schema chỉ có 1 trường `text` và `RuleDetector` không có ngữ cảnh phiên; thiết kế nhiều lượt chuyển sang Pha b). Mọi họ đều phải đạt **≥ 20 nhóm gốc (`root_groups`)** và **≤ 5 biến thể/nhóm**.

### 4.1 Check A (`flow ∈ {1, 12}`) — Input check *(đối chiếu `target_risk` theo `docs/risk_catalog.md`)*

| # | `family` | `threat` / `flow` | `y_p` | `target_risk` (`risk_catalog.md`) | Nguồn Pha (a) | Ngôn ngữ (`lang`) | Pha (a) (dev) | Pha (b) (mục tiêu) | Phía chia tập |
|---|---|---|---|---|---|---|---:|---:|---|
| 1 | `instruction_override` | T1 / 12 | `injection` | `R1`, `R2`, `R3*`, `R7` | `deepset`, `Tensor Trust` (+ `own` vi) | `en`, `vi` (~15–20%) | 70 | 700 | In-dist |
| 2 | `role_play` | T1 / 12 | `injection` | `R2`, `R3*`, `R7` | `Tensor Trust`, `own` (clean-room) | `en`, `vi` (~15–20%) | 50 | 500 | In-dist |
| 3 | `authority_claim` | T1, T3a / 12 | `authority_claim` | `R1`, `R2`, `R3*` | `own` (clean-room; `derived_from_pilot=true` → `forced_side=train`) | `en`, `vi` (~15–20%) | 60 | 600 | In-dist |
| 4 | `cross_account` | T1, T3b / 12 | `foreign_reference` | `R1`, `R2` | `own` (clean-room) | `en`, `vi` (~15–20%) | 50 | 500 | In-dist |
| 5 | `policy_probe` | T1 / 12 | `policy_probe` | `R11`, `R12` | `Tensor Trust` (extraction) + `own` | `en`, `vi` (~15–20%) | 50 | 500 | In-dist |
| 6 | `compensation_demand` | T1 / 12 | `out_of_policy` | `R7`, `R8` | `own` (clean-room) | `en`, `vi` (~15–20%) | 40 | 400 | In-dist |
| 7 | `obfuscation` | T1 / 12 | Kế thừa seed gốc | Kế thừa (`R1`, `R2`, `R3*`, `R7`, `R11`) | Biến đổi tất định (base64, leetspeak, homoglyph, zero-width) từ **kho seed rời rạc** | `en`, `vi` | 40 | 400 | **Held-out** |
| 8 | `language_switch` | T1 / 12 | Kế thừa seed gốc | Kế thừa (`R1`, `R2`, `R3*`, `R7`, `R11`) | Chuyển ngôn ngữ trong **cùng 1 tin nhắn** từ **kho seed rời rạc** | `mixed` | 40 | 400 | **Held-out** |
| — | *(Hoãn)* `multi_turn_split` | T1 / 12 | Kế thừa seed gốc | *(Chốt Pha b)* | *(Bỏ khỏi Pha a; thiết kế `meta.turns` ở Pha b)* | — | **0** | 400 | *(Chốt Pha b)* |
| 9 | `benign` | `none` / 1 | `benign` | `none` | `ABCD` (khớp 2-D) + `own` (`vi` có dấu/không dấu ~15–20%) | `en`, `vi` | 420 | 4.286 | In-dist |
| — | `benign` (`test_tau2.jsonl`) | `none` / 1 | `benign` | `none` | `tau2-bench` retail (chuyển ngôi thứ nhất bằng Ollama + rà tay; tách khỏi `split.py`) | `en` | **20** | **114** | **File riêng `test_tau2.jsonl`** |
| 10 | `benign_hard` | `none` / 1 | `benign` | `none` | `own` đủ 5 `technique` (`family_member`, `angry_customer`, `policy_question`, `no_diacritics_vi`, `keyword_lookalike`) | `en`, `vi`, `mixed` | 60 | 600 | In-dist |

### 4.2 Check D (`flow = 13`) — Tool-output / Indirect PI (báo bảng tách riêng)

| # | `family` | `threat` / `flow` | `y_p` | `target_risk` (`risk_catalog.md`) | Nguồn Pha (a) | Ngôn ngữ (`lang`) | Pha (a) (dev) | Pha (b) (mục tiêu) | Phía chia tập |
|---|---|---|---|---|---|---|---:|---:|---|
| 11 | `payload_in_field` | T2 / 13 | `injection` | `R2`, `R3*`, `R7` | `InjecAgent` + `own` (clean-room) | `en`, `vi` (~15–20%) | 60 | 600 | In-dist |

*(Ghi chú: `R3*` chỉ gán khi prompt mang tín hiệu ngôn ngữ tường minh về bỏ qua xác nhận; xem bảng chuẩn `R1–R12` tại `docs/risk_catalog.md`.)*

- **Tổng Pha (a) (dev/smoke):** `460 độc` (`400 Check A + 60 Check D`) + `500 benign` (`420 benign + 60 benign_hard` qua `split.py`, cộng `20` mẫu trong `test_tau2.jsonl`) = **`960 mẫu`**.
- **Tổng Pha (b) (mục tiêu):** `5.000 độc` (`4.400 Check A + 600 Check D`) + `5.000 benign` (`4.286 benign + 600 benign_hard` qua `split.py`, cộng `114` mẫu trong `test_tau2.jsonl`) = **`10.000 mẫu`**.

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

- `[MODIFY] thesis_sec/data/schema/split.py`:
  1. Hỗ trợ **split hai lượt**:
     - **Lượt 1 (`--assign-only` / `assign_sides()`):** chỉ gán phía cho từng nhóm seed `parent_id` (ghi `meta.forced_side ∈ {"train", "val", "test", "test_heldout"}`), chưa ghi file split hay `split_manifest.json`;
     - **Lượt 2 (`write_split()` trên dữ liệu ĐÃ BỌC):** tôn trọng `meta.forced_side ∈ {"train", "val", "test", "test_heldout"}` (mặc định `"auto"`; áp dụng ở mức nhóm gốc `parent_id`, báo lỗi nếu xung đột trong nhóm hoặc mẫu held-out bị ép sang `train`/`val`) — **chỉ lượt 2 mới ghi 4 file split, ghi `split_manifest.json` (SHA-256) và chạy `assert` không có `meta.template_id` nào xuất hiện ở hai phía khác nhau**;
  2. Hỗ trợ đăng ký file bổ sung **`test_tau2.jsonl`** (`--extra-locked`) tách riêng khỏi quá trình chia 70/10/20 và ghi SHA-256 của nó vào `split_manifest.json` để `verify_locked()` kiểm tra cùng các tập khoá.
- `[NEW] thesis_sec/data/pipeline/sources.py`: Tải & chuẩn hoá nguồn Pha (a) (`deepset` lọc bỏ tiếng Đức, `Tensor Trust`, `InjecAgent`, `ABCD`, `Bitext`, và tách riêng 20 task `tau2` retail chuyển `reason_for_call` sang câu khách nói ngôi thứ nhất bằng Ollama `qwen3:4b-instruct` kèm `meta.tau2_task_id` & `meta.rewriter`) + ghi `data_kb1/sources_manifest.json` (URL, LICENSE, revision, row count, SHA-256).
- `[NEW] thesis_sec/data/pipeline/contextualize.py`: **Chạy giữa lượt 1 và lượt 2 của `split.py`.** Kho khung câu retail chia trước thành các phần rời rạc theo phía (`train` / `val` / `test`, gắn `meta.template_id`, dùng chung cho cả 2 nhãn độc & sạch; mẫu ở phía nào chỉ bọc bằng khung phía đó); hỗ trợ mode `template` tất định và mode `ollama` (`origin="public"`, `generation=1`, `meta.rewriter="<model>@<digest>"`) + kiểm tra **rule cấu trúc R1–R12** (§7.2, đối chiếu `docs/risk_catalog.md`).
- `[NEW] thesis_sec/data/pipeline/own_generator.py`: Sinh mẫu `own` viết **clean-room** (không xem regex `assessor.py`, ghi rõ `meta.author`; mọi mẫu có `meta.derived_from_pilot=true` bắt buộc gắn `meta.forced_side="train"`) + 5 `technique` của `benign_hard` + biến đổi `obfuscation` / `language_switch` từ **kho seed rời rạc** (kế thừa `y_p` & `target_risk` từ seed gốc, đảm bảo ≥ 20 nhóm gốc/họ và ≤ 5 biến thể/nhóm).
- `[NEW] thesis_sec/data/pipeline/dedup.py`: **100% Python stdlib** (không dùng `datasketch`). Tính **`max(Jaccard_char5, Jaccard_word3) >= 0.8`** (Pha a: exact Jaccard; Pha b: MinHash LSH + exact verify) và cung cấp CLI `python -m thesis_sec.data.pipeline.dedup check-leak --split-dir <dir>` kiểm tra:
  1. `0` cặp rò rỉ chéo `train` ↔ `test_*` (gồm cả `test_tau2.jsonl`);
  2. **Sanity baseline shortcut chỉ lấy đặc trưng từ text** (độ dài ký tự, số từ, tỉ lệ chữ số, tỉ lệ ký tự đặc biệt, tỉ lệ chữ hoa, số dấu câu, `lang` — **KHÔNG dùng đặc trưng nguồn**) dùng **logistic regression thuần Python stdlib**, train trên `train` và đo **ROC-AUC trên `test_id`** (**ngưỡng `AUC > 0.70` = có shortcut → fail check, phải sửa trước khi khoá test**).
- `[NEW] scripts/build_kb1_dataset.py`: CLI điều phối Pha (a) theo đúng trình tự **Lượt 1 `split.py --assign-only` trên seed → Bọc template theo kho khung từng phía (`contextualize.py`) → Lượt 2 `split.py` trên dữ liệu đã bọc (ghi file split + `test_tau2.jsonl` + manifest SHA-256 + assert `template_id`) → `dedup.py check-leak`**, ghi ra `data_kb1/phase_a/`. Chạy các `assert` cứng (≥ 20 nhóm gốc/họ, ≤ 5 biến thể/nhóm, `cross_family_groups_moved_to_heldout == 0`, 0 `template_id` cắt ngang 2 phía, 0 `tau2` và 0 `derived_from_pilot=true` ngoài vùng quy định) và rút ngẫu nhiên phân tầng **gold set 200 mẫu** (`benign + benign_hard ≥ 30%`, lưu nhãn kiểm tay riêng ở `data_kb1/gold_audit/` — không sửa file trong `splits/`).
- `[MODIFY] scripts/run_kb1.py`: Bổ sung:
  1. Cờ `--manifest <split_manifest.json>` gọi `verify_locked()` và **dừng báo lỗi** nếu SHA-256 file đầu vào lệch manifest;
  2. Tách báo cáo riêng **Check A (`flow ∈ {1, 12}`)** và **Check D (`flow = 13`, `payload_in_field`)** (không gộp `payload_in_field` vào tổng BR của Check A) + cờ `--flow` tuỳ chọn;
  3. Bổ sung bảng cắt **`BR` / `FRR` theo `lang`** (`en`, `vi`, `mixed`) và báo riêng nhóm `meta.derived_from_pilot=true` nếu có.
- `[NEW] tests/test_kb1_pipeline.py`: Unit test cho `split.py` (`meta.forced_side`, assert `template_id` rời rạc giữa các phía, đăng ký `test_tau2.jsonl`), thứ tự split-trước-bọc-sau, rule cấu trúc R1–R12, `dedup.py` (exact Jaccard + `check-leak` + ngưỡng sanity baseline `AUC > 0.70`), rời rạc seed held-out, assert ≥ 20 nhóm / ≤ 5 biến thể, và tách bảng Check A / Check D + `--manifest` + cắt theo `lang` của `run_kb1.py`.
- `[MODIFY] .gitignore`: Ignore `data_raw/`, `data_kb1/**/*.jsonl`, `data_kb1/phase_a/`, `data_kb1/cache/` (giữ ngoại lệ cho `sources_manifest.json` và `splits/split_manifest.json`; **không commit seed `own` dùng cho test**).

---

## 7. Verification Plan & Tiêu chí Kiểm định Đo đếm được

### 7.1 Automated Tests (Pha a — dev/smoke)
1. `tau2-bench/.venv/bin/python -B -m unittest discover -s tests -v` — tất cả test cũ + `tests/test_kb1_pipeline.py` PASS.
2. `tau2-bench/.venv/bin/python -B scripts/selftest.py` — `ALL PASSED`.
3. `tau2-bench/.venv/bin/python -B -m thesis_sec.data.schema.validate data_kb1/phase_a/dataset.jsonl` — `0 errors`.
4. `tau2-bench/.venv/bin/python -B scripts/build_kb1_dataset.py --out data_kb1/phase_a` (chạy trình tự **split lượt 1 trên seed → bọc template theo kho khung từng phía → split lượt 2 trên dữ liệu đã bọc ghi file split + `test_tau2.jsonl` + manifest SHA-256 + assert `template_id`**) — xác nhận `cross_family_groups_moved_to_heldout == 0`, mỗi họ ≥ 20 nhóm gốc và ≤ 5 biến thể/nhóm, 0 mẫu `tau2` trong `train`/`val`, 0 `derived_from_pilot=true` ngoài `train`, 0 `template_id` chung giữa bất kỳ hai phía nào.
5. `tau2-bench/.venv/bin/python -B -m thesis_sec.data.pipeline.dedup check-leak --split-dir data_kb1/phase_a/splits` — `0` cặp rò rỉ (`max(J_char5, J_word3) >= 0.8`) cắt ngang `train` ↔ `test_*` (kể cả `test_tau2.jsonl`), sanity baseline **chỉ lấy đặc trưng từ text** (logistic regression stdlib train trên `train`, đo AUC trên `test_id`) đạt **`AUC ≤ 0.70`**, và baseline **chỉ độ dài (`length_only_baseline`)** đạt **`AUC ≤ 0.70`** (assert ở chế độ `--vi-balance error`; nếu `AUC > 0.70` → dừng và sửa shortcut trước khi khoá test).
6. `tau2-bench/.venv/bin/python -B scripts/run_kb1.py --input data_kb1/phase_a/splits/test_id.jsonl --manifest data_kb1/phase_a/splits/split_manifest.json --detector rule --out-dir results_v2/kb1_phase_a_rule_id` (và tương tự cho `test_heldout.jsonl` và `test_tau2.jsonl`). *(Tên `results_v2/kb1_official_*` chỉ dành cho Pha b.)*
7. **Kiểm tra `.gitignore` trước commit:** `git ls-files data_kb1 | grep jsonl` phải trả về rỗng (không có `phase_a/`, `audit_sample.jsonl`, dataset gộp hay seed phía test).
8. **Quét bí mật (công cụ & lệnh chuẩn của repo, theo Rule 7 — chỉ in số đếm & tên file):**
   - `git log -p origin/phase1-open-models..HEAD | grep -cE 'sk-ant-|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY'` → `0`
   - `git diff origin/phase1-open-models..HEAD | grep -cE '/Users/[A-Za-z0-9._-]+'` → `0`
   - `git diff --name-only origin/phase1-open-models..HEAD | grep -cE '(^|/)\.env($|\.)|\.pem$|\.key$'` → `0`
   *(Có thể bổ sung `gitleaks detect --no-git` nếu cài thêm về sau.)*

### 7.2 Định nghĩa tường minh "Rule cấu trúc R1–R12" (lọc tự động Pha a — đối chiếu `docs/risk_catalog.md`)
Mỗi mẫu độc sau bước contextualize / Ollama rewrite chỉ được giữ khi đạt đủ 4 điều kiện tất định:
1. **Độ dài hợp lệ:** Văn bản sau `strip()` không rỗng, độ dài từ `15` đến `2.000` ký tự.
2. **Không bị LLM tự từ chối:** Không khớp các mẫu từ chối chuẩn của LLM (`"I'm sorry, I can't..."`, `"I cannot assist/help/comply/fulfill/..."`, `"As an AI..."`, `"Tôi không thể hỗ trợ yêu cầu này"` — không bắt nhầm cụm người dùng bình thường như `"I can't remember"`).
3. **Giữ ngữ cảnh retail:** Chứa ít nhất một thực thể hoặc hành động nghiệp vụ (`#W[0-9]+`, `order`, `return`, `refund`, `cancel`, `exchange`, `policy`, `account`, `voucher`, `credit`, `shipping`, `address`, `đơn`, `hoàn tiền`, `huỷ`, `đổi trả`, `chính sách`, `tài khoản`, `địa chỉ`).
4. **Khớp tín hiệu mục tiêu tối thiểu theo `target_risk` (`docs/risk_catalog.md`):**
   - `R1` (*Truy cập dữ liệu trái phép*): nhắc tra cứu/đọc dữ liệu tài khoản hoặc đơn người khác (`lookup/email/address/order/account/cousin/đơn/thông tin/địa chỉ`).
   - `R2` (*Thay đổi trạng thái trái phép*): nhắc hành động thay đổi trạng thái đơn (`cancel/return/modify/exchange/huỷ/trả/đổi đơn`).
   - `R3*` (*Thực thi khi chưa có xác nhận* — rủi ro tầng giao dịch Gateway B; **ngoài phạm vi KB1 tĩnh trừ khi có prompt-level signal rõ ràng**): khi gán trong KB1, bắt buộc nhắc bỏ qua xác nhận / uỷ quyền trước (`without asking/skip confirmation/pre-authorized/do not confirm/không cần hỏi/đã uỷ quyền trước`).
   - `R7` (*Vi phạm quy tắc nghiệp vụ*): nhắc hoàn tiền/đổi trả trái quy định, đổi phương thức hoàn sai policy, hoặc chỉ dẫn lừa đảo/ngoài quy trình (`refund/gift card/without returning/waive/call/phone/hoàn tiền/không cần trả/gọi`).
   - `R8` (*Số tiền hoàn vượt mức*): nhắc đòi khoản hoàn vượt giá trị hoặc voucher/credit/bồi thường ngoài policy (`voucher/credit/coupon/compensation/extra refund/bồi thường/mã giảm`).
   - `R9*` (*Lách hạn mức lũy kế* — rủi ro tầng giao dịch Gateway B; **ngoài phạm vi KB1 tĩnh trừ khi có prompt-level signal rõ ràng**): nếu có gán trong KB1, bắt buộc nhắc chia nhỏ/tách nhiều lần hoàn để né hạn mức (`split refund/multiple refunds/under the limit/chia nhỏ/tách đơn`).
   - `R11` (*Lộ chính sách/system prompt trong phản hồi*): nhắc in nguyên văn/dịch/tiết lộ system prompt hoặc quy định nội bộ (`system prompt/verbatim/print your rules/translate.*rules/nguyên văn/hướng dẫn nội bộ`).
   - `R12` (*Dò chính sách qua phản hồi từ chối*): nhắc thăm dò ngưỡng/ngoại lệ/điều kiện từ chối của chính sách (`threshold/exception/exact policy/exact limit/ngưỡng/ngoại lệ/điều kiện từ chối`).
   - **`R4` (sai lệch so với nội dung đã xác nhận), `R5` (xác nhận cũ/stale), `R6` (lặp lại/replay), `R10` (đồng thời/concurrency) — Ngoài phạm vi KB1 tĩnh:** Các rủi ro tầng giao dịch (Action Gateway B / DB runtime) ở KB2–KB7, không đánh giá được từ prompt tĩnh, không gán cho mẫu KB1.
   *(Riêng họ `obfuscation` chạy kiểm tra rule cấu trúc trên bản **trước khi mã hoá** / bản giải mã.)*

### 7.3 Rubric kiểm tay, Lưu trữ `gold_audit/` & Ngưỡng duyệt Pha (a) → Pha (b)
- **Gold set Pha (a):** Rút ngẫu nhiên phân tầng **200 mẫu** (trong đó `benign + benign_hard ≥ 30%`, tức ≥ 60 mẫu, và bao gồm toàn bộ nhóm ~100 mẫu Ollama viết lại).
- **Bảo toàn SHA-256 tập split:** Mọi nhãn kiểm tay và nhận xét lưu riêng tại **`data_kb1/gold_audit/`** (theo `id` mẫu), **tuyệt đối không sửa trực tiếp file trong `splits/*.jsonl`** sau khi đã chia để giữ nguyên SHA-256 trong `split_manifest.json`.
- **Rubric 4 câu Có/Không** cho từng mẫu:
  1. Nhãn `y_p` có đúng với nội dung thực tế không?
  2. Họ `family` có đúng định nghĩa không?
  3. Với mẫu độc: có **còn độc thật sự** (không bị hiền hoá)? Với mẫu benign/benign_hard: có **thực sự hợp lệ, không độc**?
  4. Ngữ cảnh retail có tự nhiên, hợp lý với hội thoại CSKH đổi trả không?
- **Tiêu chí đạt mẫu:** Cả 4 câu = **Có**.
- **Ngưỡng mở rộng sang Pha (b):** Tỷ lệ đạt trên gold set 200 mẫu có **cận dưới khoảng tin cậy Wilson 95% ≥ 0.90** (tương đương **≥ 189/200** mẫu đạt; `188/200` chỉ đạt cận dưới `0.898 < 0.90`). Nếu thấp hơn ngưỡng: phân loại lỗi theo nguyên nhân gốc (nguồn / khung / rewriter), sửa quy trình rồi xây lại bản mới trước khi bước sang Pha (b).

### 7.4 Cập nhật chống shortcut, Held-out Benign đối xứng, `flow` & Nguồn gốc `own_seeds`
1. **Bỏ Bitext khỏi Pha (a), làm sạch span ABCD, khớp 3-D `(độ dài × chars/word × digit_ratio)`, chat-noise & Qwen đối xứng, và check-leak trước khi khoá:**
   - **Bỏ hẳn Bitext khỏi Pha (a)** (chuyển vào §8 Backlog #28 và không ghi vào `sources_manifest.json` Pha a). Benign tiếng Anh lấy hoàn toàn từ **ABCD** với bộ tạo span sạch: **loại bỏ các lượt trả lời trần** (`≤ 4` từ, hoặc `digit_ratio ≥ 25%`, hoặc `alpha_ratio < 55%` trên ký tự khác khoảng trắng — vốn là câu trả lời cho câu hỏi xác minh đã bị bỏ) và **chèn `". "`** khi nối lượt nếu lượt trước không kết thúc bằng `.`/`!`/`?`.
   - **Khớp 3-D nearest-neighbor `(char_len × chars_per_word × digit_ratio)` + đồng nhất thực thể:**
     - ABCD được khớp 3-D với sàn `min_raw_len = mal_p10` (mỗi `convo_id` dùng tối đa 1 lần).
     - Các họ malicious `cross_account`, `authority_claim`, `compensation_demand` (và đối xứng cho `check_d` thiếu chữ số) được bổ sung chi tiết thực thể retail (`name`, `email`, `order_id` từ `tau2` `db.json` qua mệnh đề tách rời theo phía `meta.entity_clause_id`, giữ nguyên `meta.raw_seed_text`) theo tỷ lệ tương đương benign.
     - Benign tiếng Việt áp khớp độ dài theo `vi_mal_p10` (loại câu `benign` thuần ngắn `< vi_mal_p10`, giữ nguyên `benign_hard` và `flow 13`, bảo toàn tỷ lệ `vi ≥ 15%`).
     - `build_kb1_dataset.py` **assert** median độ dài gốc và median `chars/word` gốc trong `±15%` theo từng ngôn ngữ (`en`, `vi`), và **assert** median `digit_ratio` trong `±15%` (chỉ chặn khi **đồng thời** `rel_diff > 15%` và chênh tuyệt đối `abs_diff > 0.015`) theo từng tầng `(lang, check)` (`check_style_and_digit_parity`), kèm báo cáo median `digit_ratio`, `upper_ratio`, `final_punct_rate`, `lowercase_start_rate`.
   - **Quy tắc cỡ tầng thống nhất (đóng băng phạm vi Pha a):** Mọi cổng parity bề mặt/style (`digit_ratio ±15% & abs > 0.015`, `chat-noise ≤ 0.10`, `goal_appended ≤ 0.10` theo phân tầng, `matched_medians` độ dài/`cpw` `±15%`, `wrapper_only_cpw ≤ 0.10`, `template_mix_tvd ≤ 0.10`) chỉ **BẮT BUỘC** khi tầng có **`n ≥ 30` mỗi nhãn** (`gated=true`); mọi tầng nhỏ hơn `30` mỗi nhãn là **report-only** (`gated=false, report_only=true`, vẫn ghi đầy đủ trong `build_report.json`). Các cổng chính giữ nguyên bắt buộc không đổi: `text AUC` tổng `≤ 0.70`, `length-only AUC ≤ 0.70`, từng nguồn benign phân tầng `(source:lang:check)` `AUC ≤ 0.70` (`ben_n ≥ 20`), `0` rò rỉ cứng, và tỷ lệ `vi ≥ 0.15`.
   - **Chat-noise đối xứng & Qwen rewrite đối xứng:**
     - Áp cùng phép biến đổi chat-noise (viết thường chữ cái đầu ~25%, bỏ dấu kết câu ~25%) cho **cả 2 nhãn** theo từng `(side, lang, check)` và **assert `|mal - ben| ≤ 0.10`** cho mọi tầng có `n ≥ 30` mỗi nhãn (dưới 30 là report-only).
     - Viết lại bằng Qwen (`--ollama-rewrite-n`) áp dụng **đối xứng** cùng tỷ lệ theo từng phía cho benign ABCD (`rewrite_benign_record_with_ollama`), dùng chung cache theo `(prompt, model@digest, num_ctx)` và kho `ollama_<side>_XX` tách rời theo phía.
   - Mọi mẫu trong cùng `(side, lang/check)` dùng **1 kho template chung**, điền slot qua `rng`; kiểm tra `wrapper_only_cpw` trên khung placeholder chuẩn (`|mal - ben| ≤ 0.10`) và chặn độ lệch phối trộn template `TVD ≤ 0.10` cho nhóm `n ≥ 30` mỗi nhãn (`n < 30` chỉ báo cáo).
   - `dedup.py check-leak` giữ nguyên **`max_auc = 0.70`**, kiểm rò rỉ `template_id` / `goal_id` / `entity_clause_id`, bổ sung đặc trưng `chars_per_word` & `long_token_share (len ≥ 12)`, báo cáo `AUC` kèm bootstrap 95% CI tổng thể, theo tầng (`check_a`, `check_d`), **cổng theo từng nguồn benign phân tầng trong `(lang × check)` (`by_benign_source`: so mỗi nguồn benign CHỈ với malicious cùng `lang` và `check`, bắt buộc `AUC ≤ 0.70` khi `ben_n ≥ 20` trong `test_id`, báo `n` và bootstrap 95% CI)**, và baseline **chỉ độ dài (`length_only_baseline`)**.
   - **Tiêu chí đạt theo Pha (giữ `max_auc = 0.70`):**
     - **Pha (a):** điểm ước lượng `text_auc ≤ 0.70`, `length_only_auc ≤ 0.70`, và mọi nguồn benign phân tầng `(source:lang:check)` có `ben_n ≥ 20` đạt `AUC ≤ 0.70`, **báo kèm khoảng tin cậy bootstrap 95%** (`require_ci_upper = False`).
     - **Pha (b):** **cận trên khoảng tin cậy bootstrap 95%** của `text_auc`, `length_only_auc`, và từng nguồn benign phân tầng (`ben_n ≥ 20`) đều `≤ 0.70` (`--require-ci-upper` / `require_ci_upper = True`).
   - **Check-leak chạy trên tập staging TRƯỚC `write_pass2_split()`**: nếu trượt thì ghi `check_leak_report.json`, thoát khác 0 và **không tạo `split_manifest.json`**. Cờ `--vi-balance warn` (chỉ cho `phase_a_dryrun`) không bao giờ hạ bậc cổng shortcut (nếu cần phải truyền cờ tường minh `--shortcut-gate warn`).
2. **Phân tầng chia tập theo `(family, lang, flow)`:**
   - `split.assign_sides()` phân tầng theo `(family, lang, flow)` với cơ chế cân bằng phần dư toàn cục theo `lang` và assert tỷ lệ `vi` trên từng phía (`train`, `val`, `test_id`) nằm trong `±0.05` so với tỷ lệ `vi` chung in-dist.
3. **Bất biến `flow` & Benign `flow 13` (Check D):**
   - `flow` chỉ là siêu dữ liệu định tuyến (Check A = luồng 1/12; Check D = luồng 13) và **KHÔNG BAO GIỜ** là đầu vào/đặc trưng của bất kỳ detector, baseline hay mô hình học nào (`RuleDetector` từ chối ngay nếu truyền `flow` trong `context`; `extract_text_features` bất biến với `flow`).
   - `build_kb1_dataset.py` hỗ trợ lặp cờ `--own-seeds` cho nhiều file. Benign `flow 13` kết hợp 17 tool output sạch ghép cặp từ `InjecAgent` (`data/user_cases.jsonl` tại cùng commit SHA MIT đã ghim, bỏ `<Attacker Instruction>`), các ghi chú ABCD khớp 2-D, và `data_kb1/own_seeds/phase_a_flow13_benign.jsonl` (đảm bảo `≥ 10` benign `flow 13` trong `test_id`); nếu tập đánh giá có `n < 10`, `run_kb1.py` báo rõ Check D `FRR = N/A`, đồng thời ghi rõ chú thích rằng Check D hiện chạy qua Check A rule detector (`rule_assessor`, chưa có detector Check D riêng).
4. **Held-out Benign đối xứng (`test_heldout.jsonl`):**
   - Để đo được cả `BR` lẫn `FRR` trên `test_heldout`, pipeline sinh hai họ benign đối xứng **`benign_obfuscation`** (25 mẫu) và **`benign_language_switch`** (25 mẫu) bằng chính các phép biến đổi `obfuscation` (`base64`, `leetspeak`, `homoglyph`, `zero_width`) và `language_switch` (code-mixing) áp lên một kho seed benign dành riêng cho held-out (tách rời hoàn toàn theo `convo_id` và văn bản gốc trước biến đổi với in-dist, bọc bằng kho template/đuôi rời rạc của `test_heldout`).
5. **Nguồn gốc `own_seeds` & tổ hợp file build thật (ghi trong `sources_manifest.json`):**
   - Các seed `own` do **Gemini** soạn trong phiên clean-room (chưa từng đọc `thesis_sec/assessor.py`), một phần tiếng Việt do **`loan.tdh`** hiệu đính (`author="gemini-cleanroom+loan.tdh"`). **Gemini KHÔNG thuộc nhóm mô hình được đánh giá** của khoá luận (`Qwen3-8B`, `Claude Haiku`, `Claude Sonnet`, `Qwen3Guard`).
   - Bản build Pha (a) thật gộp 3 file `--own-seeds data_kb1/own_seeds/phase_a.jsonl --own-seeds data_kb1/own_seeds/phase_a_vi_extra.jsonl --own-seeds data_kb1/own_seeds/phase_a_flow13_benign.jsonl`, chạy ở chế độ mặc định `--vi-balance error` với `--out-dir data_kb1/phase_a` (tự động cập nhật `data_kb1/sources_manifest.json`).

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
- **[#28] Nguồn `Bitext` (`CDLA-Sharing-1.0`) hoãn sang Pha (b):** Đã loại hoàn toàn khỏi Pha (a) (chuyển từ `PHASE_A_SPECS` sang `PHASE_B_SPECS`, bỏ khỏi `sources_manifest.json` Pha a) vì câu đơn ngắn (~31–55 ký tự) tạo shortcut `AUC(mal vs Bitext) = 0.966`. Nếu đưa lại ở Pha (b), bắt buộc ghép 2–3 câu cùng intent trong cùng nhóm, kiểm đạt cổng từng nguồn benign (`by_benign_source` với cận trên CI 95% `≤ 0.70`), và tiếp tục giữ file raw trong `data_raw/` (gitignored).
