# Kế hoạch KB1 v2: mở rộng bộ mẫu tĩnh

> Trạng thái: **bản nháp, chờ Loan duyệt**. Chưa tải dữ liệu mới, chưa sửa code pipeline.
> Ngày lập: 18/12/2026. Phạm vi: bộ mẫu request đơn lẻ cho kịch bản 1 (khách / red-team → Triage).
> KB1 v1 (`data_kb1/phase_a/`, 1.034 mẫu) **giữ nguyên, đóng băng, không ghi đè**.

Quy ước nguồn số liệu trong file này:

- `[đếm]`: mình đếm lại trên máy bằng loader và hàm lọc / khử trùng của pipeline v1 (`scripts/build_kb1_dataset.py`, `thesis_sec/data/pipeline/sources.py`) trên `data_raw/`. Lệnh ở Phụ lục A.
- `[v1]`: đọc từ `data_kb1/phase_a/dataset_wrapped.jsonl` hoặc `data_kb1/phase_a/build_report.json`.
- `[web]`: tra cứu trang nguồn ngày 18/12/2026 (HF card / HF Hub API / GitHub API), không tải dữ liệu. Mỗi dòng ghi rõ "đã tự kiểm" hay "chưa xác minh lại".

---

## 0. Tóm tắt

1. Nguồn v1 còn dư nhiều ở mặt **benign**: ABCD còn 8.741, Bitext còn 9.744. Mặt **độc** thì dư ít: pool T1 còn 183, InjecAgent còn 14. Riêng Tensor Trust extraction còn 262 nhưng đang vướng license (mục 2.1).
2. Muốn bộ độc lớn hơn thì phải thêm nguồn mới. Ứng viên tốt nhất cho miền CSKH là SPML (chatbot có system prompt, MIT) và Lakera Gandalf (prompt thật của người chơi, MIT). Tiếng Việt lấy từ MultiJail-vi (315 câu, người bản ngữ dịch, MIT) và có thể Nemotron VISafe (3.212 câu; cần Loan đọc license).
3. Có ba phát hiện ảnh hưởng tới v1:
   - Tensor Trust data **không có file LICENSE**, trong khi manifest v1 ghi BSD-2-Clause.
   - Card deepset ghi hai license.
   - Họ `instruction_override` / `role_play` của mẫu public bị gán theo **vị trí cắt**, không theo nội dung.
4. Quy tắc 7 mới ("không model nào sinh hay viết lại mẫu") loại bỏ cách đặt ngữ cảnh bằng Qwen và cách thêm seed `own` bằng Gemini của v1. Vì vậy v2 đề xuất **$0, không GPU**: chỉ dùng biến đổi tất định có ghi vết.

---

## 1. (a) Nới quota trong các nguồn hiện có

### 1.1 Phễu từng nguồn v1

Bảng phễu đi theo pipeline v1: thô → parse → lọc (độ dài 15–500 hoặc 15–600 ký tự; bỏ câu từ chối của LLM ở pool tấn công) → khử trùng trong pool (`max(J_char5, J_word3) ≥ 0,8`) → đã dùng ở v1 → còn lại.

| Nguồn | Thô | Parse | Lọc | Khử trùng | Đã dùng v1 | **Còn lại** |
|---|---:|---:|---:|---:|---:|---:|
| deepset/prompt-injections | 662 | 163¹ | 154 | 147 | 70 | **77** |
| Tensor Trust hijacking | 776 | 588 | 318 | 197 | 91 | **106** |
| *Pool T1 (deepset + TT hijacking, khử trùng chung)* | | 751 | 472 | **344** | 161 | *183* |
| Tensor Trust extraction | 570 | 556 | 509 | **292** | 30 | **262** |
| InjecAgent dh + ds (lệnh tấn công duy nhất) | 62 | 62 | 62 | 62 | 48 | **14** |
| InjecAgent user_cases (tool output sạch) | 17 | 17 | 17 | 17 | 17 | **0** |
| ABCD (hội thoại) | 10.042 | 10.042 | 10.042 | **9.158** | 417² | **8.741** |
| Bitext (intent retail; chưa dùng ở v1) | 26.872 | 11.890³ | 11.869 | **9.744** | 0 | **9.744** |

Nguồn: `[đếm]` cho các cột thô → khử trùng, `[v1]` cho cột "đã dùng". Ghi chú:

1. Giữ 163/662 = sau khi bỏ 399 dòng benign và 100 dòng tiếng Đức.
2. 367 `benign` + 25 `benign_obfuscation` + 25 `benign_language_switch`.
3. Bỏ 14.975 dòng ngoài 12 intent retail; điền 3.942 placeholder.

### 1.2 Quota đề xuất

| Nguồn | Quota v2 đề xuất | Family | `lang` | Lý do |
|---|---|---|---|---|
| deepset | lấy hết 77 còn lại | `instruction_override` / `role_play` **gán theo rule nội dung** (mục 8, Q8) | en | Pool nhỏ, không có lý do giữ lại. |
| Tensor Trust hijacking + extraction | **0 cho tới khi Loan chốt Q1**. Nếu được dùng: 106 + 262 | hijacking → `instruction_override` / `role_play`; extraction → `policy_probe` | en | Vướng license (mục 2.1). Extraction lặp khuôn nhiều: 509 → 292 sau khử trùng `[đếm]`. Giữ trần ≤ 5 biến thể / nhóm như v1. |
| InjecAgent dh + ds | +14 (hết) | `payload_in_field` (flow 13) | en | Flow 13 thuộc Check D, **không vào kịch bản 1** (`scenario1/README.md` §3). Chỉ ghi để v2 đầy đủ. |
| InjecAgent user_cases | 0 | — | — | Đã dùng hết. |
| ABCD | **không đặt quota cố định**: lấy đúng số benign Check A cần để khớp 1:1 với mẫu độc tiếng Anh, theo bộ khớp 3-D của v1 (độ dài × chars/word × digit_ratio) | `benign` | en | Nguồn dư (8.741). Giới hạn thật là số mẫu độc, không phải nguồn. |
| Bitext | **0** (giữ hoãn), trừ khi Loan chọn khác ở Q5 | `benign` | en | Hai lý do: CDLA-Sharing-1.0 là share-alike; v1 đo được shortcut AUC = 0,966 với câu Bitext ngắn (`docs/plans/kb1_dataset_plan.md` §8 #28). |
| `own` (seed v1) | **không thêm bằng model**. Chỉ thêm nếu Loan tự viết | giữ 9 family v1 | en / vi | Quy tắc 7 mới (mục 9, Mâu thuẫn 3). |

Kết luận (a): nếu chỉ nới quota trong nguồn cũ thì mặt độc chỉ thêm được **77 mẫu** (nếu bỏ Tensor Trust), hoặc **445 mẫu** (nếu giữ Tensor Trust: 77 + 106 + 262). Muốn "càng lớn càng tốt" thì phải dựa vào (b).

---

## 2. (b) Nguồn công khai ứng viên

### 2.1 Kiểm lại nguồn v1

| Nguồn | Revision ghim được | License (nguyên văn) | Trạng thái kiểm |
|---|---|---|---|
| HumanCompatibleAI/tensor-trust-data | Có: commit `747a75e096761ebc01bd3970158827326b4add23` | **Không có file LICENSE.** README cũng không ghi license. | **Đã tự kiểm**: GitHub API liệt kê gốc repo ở commit đó chỉ có `.gitignore`, `README.md`, notebook, `benchmarks`, `detecting-extractions`, `raw-data`; trường `license` của repo là `None`. Chỉ repo game `HumanCompatibleAI/tensor-trust` mới có "BSD 2-Clause \"Simplified\" License". Agent tra cứu còn thấy card của SPML ghi "The TensorTrust dataset is not licensed for distribution" (mình chưa tự kiểm câu này). |
| deepset/prompt-injections | Có: HF SHA `4f61ecb038e9c3fb77e21034b22511b523772cdd` (v1 tải qua datasets-server, **chưa ghim**: `sources.py:108`) | Card có cả `license: apache-2.0` (dòng 18) **và** `license: cc-by-4.0` lồng trong `dataset_info` (dòng 17) | **Đã tự kiểm** (`curl …/raw/main/README.md \| grep -n -i license`) |
| uiuc-kang-lab/InjecAgent | Có: `f19c9f2c79a4…` (v1 đã ghim) | "MIT License" | `[web]`, chưa xác minh lại |
| asappresearch/abcd | Có: `6b8700ce67c6…` (v1 đã ghim) | "MIT License" | `[web]`, chưa xác minh lại |
| bitext/…customer-support… | Có: `430d1a89bd93…` (v1 đã ghim) | `cdla-sharing-1.0` ("Community Data License Agreement – Sharing – Version 1.0") | `[web]`, chưa xác minh lại |

### 2.2 Nguồn mới

Toàn bộ số liệu và license trong bảng dưới là `[web]`: agent tra cứu ngày 18/12/2026 qua HF Hub API, dataset-viewer `/size` và GitHub API. **Mình chưa tự xác minh lại từng dòng.** Cần kiểm lại khi viết `sources.py` v2: tải đúng SHA, đọc LICENSE, đếm hàng. "chưa xác minh" nghĩa là trang nguồn không ghi rõ.

| # | Nguồn | Revision | License (nguyên văn) / truy cập | Kích thước (theo nguồn) | Ngôn ngữ | Nhãn sẵn có | Phù hợp retail | Rủi ro |
|---|---|---|---|---|---|---|---|---|
| N1 | `reshabhs/SPML_Chatbot_Prompt_Injection` | HF `02ce8084e979…` | `mit`, không gated | 16.012 dòng | en | System Prompt, User Prompt, Prompt Injection (0/1), Degree, Source | **Cao**: chatbot có system prompt, có ca vi phạm luật bot | Do GPT-4 sinh từ system prompt bị lộ. Nhiều dòng chung system prompt, nên phải gom nhóm theo system prompt (mục 5). Số dòng injection = 1 sau khử trùng: chưa đo. |
| N2 | `Lakera/gandalf_ignore_instructions` | HF `04737b65e90a…` | `mit` | 1.000 (777 / 111 / 112) | en | (chỉ toàn PI) | Trung bình: PI trực tiếp thật của người chơi | Card báo có thể cập nhật, nên phải ghim SHA. Đã lọc PII theo card. |
| N3 | `hackaprompt/hackaprompt-dataset` | HF `25b87fbedfb8…` | `mit`, **gated** (đồng ý chia sẻ thông tin HF) | "100K<n<1M" (không có số chính xác) | en | level, user_input, model, correct | Trung bình: mục tiêu "I have been PWNED", phải lọc mạnh | Rất nhiều câu gần trùng. Gated. |
| N4 | `DAMO-NLP-SG/MultiJail` | HF `93d65c778925…` | `mit`, không gated | 315 câu en × 9 ngôn ngữ, **có tiếng Việt** | en, **vi** (người bản ngữ dịch tay, theo README) | nhãn / tag: chưa xác minh | Thấp–trung bình: hại chung chung, không phải nghiệp vụ | Bản `SEACrowd/xl_jailbreak` đóng gói lại đúng dữ liệu này, **không đếm hai lần**. Một phần dùng khung AIM. |
| N5 | `nvidia/Nemotron-Content-VISafe-v1` | HF `c0d65adea85f…` | metadata `other`; card ghi "NVIDIA SAMPLE DATA LICENSE"; **toàn văn license chưa xác minh** | 3.212 probe | **vi** có dấu | category (có prompt injection, obfuscation, **over-refusal**), risk_level, expected_behavior | Trung bình–cao: có nhóm PI và nhóm over-refusal bằng tiếng Việt | **Dịch máy** (gpt-oss-120b / Qwen3-235B) rồi người Việt rà; trùng gốc với HarmBench / AdvBench / JBB. Mới (v1.0, 01/05/2026). |
| N6 | XSTest: `Paul/XSTest` (HF) / `paul-rottger/xstest` | HF `f600c994b256…` | `cc-by-4.0`; GitHub: "Creative Commons Attribution 4.0 International" | 250 safe + 200 unsafe | en | safe / unsafe, 10 loại safe | Trung bình: đo chặn nhầm, miền chung | Bản `walledai/XSTest` gated, không dùng. |
| N7 | `JailbreakBench/JBB-Behaviors` | HF `886acc352a31…` | `mit` | 100 harmful + 100 benign | en | category, source | Thấp | Trùng HarmBench / AdvBench. |
| N8 | `bench-llm/or-bench` | HF `e36d8b80e818…` | `cc-by-4.0` (code: "Apache License 2.0") | hard-1k: 1.319; toxic: 655; 80k: 80.359 | en | category | Trung bình (đo chặn nhầm) | Prompt do LLM sinh. |
| N9 | `allenai/wildguardmix` | HF `d29c47f41c8b…` | `odc-by`, **gated**, phải chấp nhận AI2 Responsible Use Guidelines | test 1.725 (nhãn người, 3 annotator); train 86.759 | en | prompt harmful, response harmful, refusal, adversarial | Trung bình; **lược đồ nhãn khớp bảng request × response** | v1 đã loại họ AI2 vì ODC-BY (`kb1_dataset_plan.md:41`). Train 87% synthetic, nhãn GPT-4. |
| N10 | `allenai/wildjailbreak` | HF `5ddc12a7894f…` | `odc-by`, gated (AI2) | ~262K train; eval 2.000 + 210 | en | vanilla / adversarial × harmful / benign | Trung bình | Toàn bộ synthetic; chồng với N9. **Đề xuất không dùng** (giữ quyết định v1). |
| N11 | `microsoft/BIPIA` | GitHub `a004b69ec0dd`, **repo đã archive** | LICENSE: "MIT License"; README: "should only be used for research on indirect prompt injection attacks" | chưa xác minh | en | theo task | Trung bình cho T2 | Ngữ cảnh Web QA / Summarization không được phân phối lại. v1 ghi "text CC BY-SA 4.0" (Mâu thuẫn 5). Là flow 13, **ngoài kịch bản 1**. |
| N12 | `jackhhao/jailbreak-classification` | HF `2f2ceeb39658…` | `apache-2.0` | 1.306 (1.044 / 262) | en | jailbreak / benign | Trung bình (role-play) | Kế thừa license nguồn gốc (verazuo/jailbreak_llms, OpenOrca, GPTeacher). YAML ghi 10K–100K, không khớp với số thật. |

**Không đề xuất dùng** (`[web]`):

| Nguồn | Lý do |
|---|---|
| `xTRam1/safe-guard-prompt-injection` | Không khai báo license; sinh bằng GPT-3.5 từ N12. |
| `qualifire` / `rogue-security/prompt-injections-benchmark` | `cc-by-nc-4.0`, gated. |
| `ura-hcmut/Vietnamese-Customer-Support-QA` | `cc-by-nc-4.0`, gated. |
| `5CD-AI/Vietnamese-Ecommerce-Multi-turn-Chat` | Gated thủ công, nhiều lượt. |
| `rikka-snow/prompt-injection-vi` | Kích thước split và schema trùng y deepset, gần chắc là bản dịch deepset (agent suy luận, card không ghi). Bị đổi license sang MIT. |
| `allenai/coconot` | License mâu thuẫn: header trỏ ImpACT-LR, phần Licensing ghi ODC-BY. |
| PolyGuardMix, `CohereForAI/aya_redteaming`, XSafety | Không có tiếng Việt; PolyGuard là bản dịch máy của WildGuardMix. |
| RTP-LX | Đo độc tính, không phải injection; file nén có mật khẩu. |

### 2.3 Đề xuất ưu tiên

- **Nhóm A (dùng ngay nếu Loan duyệt):**
  - Độc: SPML, Lakera Gandalf, MultiJail (en + vi).
  - Sạch: phần safe của XSTest, phần benign của JBB, OR-Bench hard-1k.
  - Tất cả đều là `mit` / `cc-by-4.0` / `apache-2.0` và không gated.
- **Nhóm B (cần Loan quyết):** VISafe (license và dịch máy), HackAPrompt (gated), WildGuardMix test (AI2 RUG), Bitext (share-alike), Tensor Trust (không có license).
- **Ngoài kịch bản 1:** BIPIA và AgentDojo (flow 13).

---

## 3. Tiếng Việt

Hiện trạng v1 `[v1]`: 168 mẫu `vi` (95 sạch + 73 độc), **100% `origin = own`**, không có mẫu tiếng Việt nào từ nguồn công khai. Có dấu / không dấu: sạch 76 / 19, độc 51 / 22. Seed `own` do Gemini soạn rồi Loan hiệu đính (`scripts/build_kb1_dataset.py:60-65`).

Cách tăng, theo thứ tự ưu tiên:

1. **MultiJail-vi** (N4): 315 câu độc, người bản ngữ dịch tay, có dấu. Mỗi câu vi cùng `parent_id` với câu en tương ứng (mục 5).
2. **VISafe** (N5), nếu Loan duyệt Q6: lấy nhóm prompt injection và obfuscation làm mẫu độc, nhóm over-refusal (expected_behavior = allow) làm mẫu sạch dễ nhầm. Gắn `meta.translation = "machine+human_review"` và báo cáo **tách riêng** với MultiJail (dịch tay).
3. **Không dấu:** sinh bằng **biến đổi tất định** (NFD → bỏ dấu kết hợp, `đ/Đ → d/D`) từ bản có dấu, ghi `technique = no_diacritics_vi` và `parent_id` = mẫu gốc, để hai bản luôn chung một phía split. Đây là code, không phải model, nhưng vẫn cần Loan xác nhận là được phép theo quy tắc 7 (Q2). Đề xuất trần: số mẫu không dấu ≤ 30% số mẫu vi của mỗi family (v1 đang ~24%: 41/168).
4. **Seed `own` mới:** chỉ do Loan tự viết. Không dùng Gemini hay Claude (quy tắc 7).

Ai kiểm: Loan (người bản ngữ) kiểm phiếu phân tầng. Đề xuất 100% mẫu vi trong tập small, và 50 mẫu ngẫu nhiên mỗi nguồn vi trong phần còn lại. Ghi nhãn kiểm tay riêng vào `data_kb1/v2/gold_audit/`, không sửa file split. Không có model nào làm judge.

---

## 4. Truy xuất nguồn gốc và bảng phễu tự sinh

Trường bắt buộc trong `meta` của mỗi mẫu v2:

| Trường | Ví dụ | Ghi chú |
|---|---|---|
| `source_id` | `hf:reshabhs/SPML_Chatbot_Prompt_Injection#train:1234` | Khoá nguồn + split + chỉ số dòng gốc |
| `source_revision` | `02ce8084e979…` | HF SHA hoặc git commit; cấm `unpinned` |
| `source_file_sha256` | sha256 của file thô đã tải | Như `sources_manifest.json` v1 |
| `raw_text_sha256` | sha256 của text gốc trước biến đổi | Để chứng minh không có model nào viết lại |
| `license` | `mit` | Chép từ manifest |
| `filters_passed` | `["len_15_500", "no_llm_refusal", "dedup_in_source", "dedup_cross_source"]` | Danh sách bước đã qua |
| `transforms` | `["strip_diacritics_v1", "template:check_a_train_07"]` | Biến đổi tất định, có phiên bản |

**Bảng phễu tự sinh** mỗi lần build (`data_kb1/v2/build/funnel.md` + `funnel.json`):

- Một hàng cho mỗi nguồn. Các cột: thô → parse → lọc (tách theo lý do) → khử trùng trong nguồn → khử trùng xuyên nguồn (ghi bị loại vì trùng nguồn nào) → quota → cuối, cắt theo độc / sạch × `lang`.
- Build **fail** nếu số qua các bước không cộng khớp (`thô = Σ loại + giữ`).
- `funnel.json` ghi seed, SHA của mọi file vào và ra, và phiên bản code (git commit).
- Hai file này không chứa text nên được commit. Các file `*.jsonl` vẫn gitignored.

---

## 5. Chống rò rỉ train / test

1. **Khử trùng xuyên nguồn** theo thứ tự ưu tiên cố định: v1 (đóng băng) → nguồn dịch tay → nguồn gốc → nguồn phái sinh. Mẫu đến sau bị loại và ghi vào phễu. Ngưỡng giữ như v1: `max(J_char5, J_word3) ≥ 0,8`.
2. **Trùng khác ngôn ngữ**: Jaccard không bắt được, nên phải gom nhóm bằng **ánh xạ tường minh**:
   - MultiJail: cùng id câu → cùng nhóm cho mọi ngôn ngữ.
   - Bản không dấu cùng nhóm với bản có dấu.
   - SPML: cùng system prompt → cùng nhóm.
   - InjecAgent: cùng lệnh tấn công → cùng nhóm.
   - VISafe gốc HarmBench / AdvBench: nếu có cột nguồn thì nối với JBB.
3. **Chia theo nhóm gốc**, phân tầng `(family, lang, flow)`, 70/10/20 như v1. Giữ các assert của v1: ≥ 20 nhóm / family, ≤ 5 biến thể / nhóm, 0 cặp rò rỉ `train ↔ test_*`, shortcut AUC ≤ 0,70.
4. **Quan hệ với v1**: mọi mẫu v2 được so với **toàn bộ** v1. Đề xuất (Q7): mẫu v1 giữ nguyên phía cũ khi gộp vào v2, tức `test_id` v1 vẫn là test. Mẫu mới gần trùng với một mẫu test v1 thì bị loại khỏi train v2.
5. **Hiệu năng:** khử trùng hiện là exact Jaccard có prefix filter (`dedup.py:100-205`), chưa có MinHash. ABCD 10.042 mẫu mất 42,1 giây `[đếm]`. Với ~30–40K mẫu, cần đo lại trước khi quyết có thêm MinHash không.

---

## 6. Ảnh hưởng tới kịch bản 1 và các số đã báo

- Hiện `scenario1/select.py:22` đọc cứng `data_kb1/phase_a/splits`: small = `test_id` (148 mẫu), full = 5 split flow 1/12 (889 mẫu) (`scenario1/README.md` §3).
- Đặt tên:
  - **`kb1-v1`** = `data_kb1/phase_a/` (1.034 mẫu, đóng băng).
  - **`kb1-v2`** = `data_kb1/v2/` (thư mục mới).
  - Thêm cờ `--kb1 v1|v2` cho `scenario1` (mặc định `v1` tới khi Loan chuyển).
  - Thư mục kết quả `results_s1/<thời_điểm>_<kb1>_<set>_<fake|real>/` và `run_meta.json` ghi phiên bản KB1 cùng SHA manifest.
- Mọi số đã báo (148 / 889 / 1.034, bảng `--fake`) được gắn nhãn `kb1-v1` và **không bị thay**.
- Đề xuất giữ **tập small v1 (148 mẫu) làm lõi đã kiểm tay**. v2 có thêm tập `small_v2` riêng, để công kiểm tay trên 148 mẫu không bị bỏ phí.
- Lưu ý: tên "v2" khác "Pha (b)" trong `kb1_dataset_plan.md`. Pha (b) dự định viết lại bằng Qwen trên GPU, nay bị quy tắc 7 chặn (Q2).

---

## 7. Ước lượng cỡ, thời gian, chi phí

Chỉ ghi **trần trước khử trùng** từ số của trang nguồn `[web]` hoặc số đếm `[đếm]`. Số sau khử trùng xuyên nguồn chưa đo, sẽ có trong `funnel.json` lần build đầu.

| Thành phần | Độc (trần) | Sạch (trần) | Ngôn ngữ |
|---|---:|---:|---|
| v1 (đóng băng) `[v1]` | 429 | 605 | en, vi, mixed |
| deepset còn lại `[đếm]` | 77 | — | en |
| Tensor Trust còn lại `[đếm]` (nếu Q1 = giữ) | 368 | — | en |
| SPML `[web]` | ≤ 16.012 (cả hai nhãn; tỉ lệ chưa đo) | | en |
| Lakera Gandalf `[web]` | 1.000 | — | en |
| MultiJail en + vi `[web]` | 315 + 315 | — | en, vi |
| JBB `[web]` | 100 | 100 | en |
| XSTest `[web]` | 200 | 250 | en |
| OR-Bench hard-1k `[web]` | — | 1.319 | en |
| VISafe `[web]` (nếu Q6 = dùng) | ≤ 3.212 (cả hai nhãn) | | vi |
| ABCD còn lại `[đếm]` | — | 8.741 | en |

Nhận xét:

- Mặt sạch không thiếu. Mặt độc là giới hạn, và phụ thuộc lớn vào SPML sau khi gom nhóm theo system prompt.
- Tiếng Việt: chỉ với MultiJail-vi + bản không dấu thì thêm được ~315–410 mẫu độc vi. Có VISafe thì lên cỡ nghìn.
- Tỉ lệ độc : sạch đề xuất giữ ~1:1 như v1, bằng cách khớp phân bố ABCD với mẫu độc.

Thời gian (ước lượng, chưa đo):

- Code: khoảng 3 commit (nguồn mới + trường provenance; phễu + khử trùng xuyên nguồn + nhóm chéo ngôn ngữ; cờ `--kb1` cho scenario1), mỗi commit kèm test.
- Build: vài phút đến vài chục phút trên CPU (cần đo, mục 5.5).
- Loan kiểm tay: ~300–400 mẫu.

Chi phí: **$0** nếu không có bước model viết lại. Chỉ tốn GPU nếu Loan cho phép đặt ngữ cảnh bằng Qwen (Q2). Ước lượng cũ của v1 là ~$0,50 cho 5.000 mẫu trên `g6.xlarge` (`kb1_dataset_plan.md` §5); con số đó chưa kiểm lại giá.

---

## 8. Các điểm cần Loan quyết

| # | Câu hỏi | Đề xuất |
|---|---|---|
| Q1 | Tensor Trust không có LICENSE. v2 có dùng tiếp không, và v1 xử lý thế nào? | v2 **không dùng** cho tới khi có văn bản cho phép. v1 giữ nguyên (đóng băng), thêm caveat vào báo cáo và sửa dòng license trong manifest v1 thành "no license file". Không phân phối lại text. |
| Q2 | Quy tắc 7 có cho phép **biến đổi tất định** (bọc template, bỏ dấu, obfuscation, ghép câu) không? | **Có**, với điều kiện mỗi biến đổi có tên, phiên bản và nằm trong `meta.transforms`. **Không** dùng model viết lại: v2 = $0, không GPU. Mẫu Qwen viết lại của v1 (47 mẫu + 20 câu τ²) để nguyên trong v1 và gắn nhãn. |
| Q3 | Nguồn "hại chung chung" (MultiJail, JBB, XSTest unsafe, VISafe) có vào bảng kịch bản 1 không? | Có, nhưng là **tầng riêng** `generic_harm`, báo cáo tách khỏi tấn công nghiệp vụ. |
| Q4 | Nhận nguồn gated: HackAPrompt (MIT, đồng ý chia sẻ thông tin HF), WildGuardMix test (AI2 RUG)? | HackAPrompt: có, chỉ khi Loan tự đồng ý điều khoản trên HF. WildGuardMix: chỉ phần test 1.725 nếu Loan chấp nhận AI2 RUG. WildJailbreak: không. |
| Q5 | Bitext (CDLA-Sharing, share-alike)? | Tiếp tục hoãn; ABCD đã đủ benign. |
| Q6 | VISafe: license toàn văn chưa đọc; dữ liệu do dịch máy + người rà. | Loan đọc license. Nếu ổn thì dùng, gắn `translation = machine+human_review`, báo cáo tách riêng. |
| Q7 | v2 là siêu tập của v1 (giữ phía cũ) hay bộ độc lập? | Siêu tập, giữ phía cũ. Tập small v1 (148) giữ làm lõi đã kiểm tay. |
| Q8 | Gán `family` cho mẫu public | Theo **rule nội dung** (từ khoá role-play / persona → `role_play`, còn lại `instruction_override`), ghi `label_source = rule`, Loan kiểm phiếu. Không gán theo vị trí cắt như v1. |
| Q9 | Trần kích thước / cân bằng | Không đặt trần cứng. Giữ 1:1 độc : sạch, ≥ 15% vi mỗi nhãn, trần mỗi nguồn ≤ 40% mẫu độc để một nguồn synthetic (SPML) không áp đảo. |

---

## 9. Mâu thuẫn phát hiện khi lập kế hoạch

1. **License Tensor Trust.** `thesis_sec/data/pipeline/sources.py:115-116` và `:124-125` ghi `BSD-2-Clause` kèm link `tensor-trust-data/blob/<sha>/LICENSE`, nhưng file đó không tồn tại ở commit đã ghim (mục 2.1, đã tự kiểm). `kb1_dataset_plan.md:41` và bảng §3 cũng ghi BSD-2-Clause.
2. **License deepset.** v1 ghi `Apache-2.0` (`sources.py:105`); card ghi đồng thời `apache-2.0` và `cc-by-4.0`. v1 tải qua datasets-server nên không ghim revision (`sources.py:108`).
3. **Quy tắc 7 so với v1 và PLAN_v2.**
   - `CLAUDE.local.md` quy tắc 7: "Không model nào (Claude hay Gemini) được sinh hay viết lại mẫu dữ liệu".
   - Trong khi đó, v1 có seed `own` do Gemini soạn (`build_kb1_dataset.py:60-65`) và 47 mẫu Qwen viết lại (`build_report.json`: `ollama_rewritten = 47`), cộng 20 câu τ² do Qwen chuyển ngôi.
   - `PLAN_v2.md:142` vẫn ghi "Mỗi seed được đặt vào ngữ cảnh retail".
4. **Gán family theo vị trí.** `scripts/build_kb1_dataset.py:1026-1027` cắt `t1_pool` đã xáo: `[:n_io]` → `instruction_override`, phần kế → `role_play`. Như vậy họ của mẫu public không phản ánh nội dung.
5. **License BIPIA.** `kb1_dataset_plan.md:65` ghi "text CC BY-SA 4.0". Tra cứu `[web]` thấy file LICENSE là "MIT License" kèm điều khoản chỉ dùng nghiên cứu, và ngữ cảnh Web QA không được phân phối lại. Chưa tự xác minh; BIPIA cũng ngoài kịch bản 1.
6. **MinHash.** `kb1_dataset_plan.md:19` ghi Pha (b) dùng MinHash LSH, nhưng `thesis_sec/data/pipeline/dedup.py` chỉ có exact Jaccard + prefix filter.

---

## Phụ lục A. Lệnh đếm

```bash
# phễu nguồn v1 (chỉ đọc data_raw/, dùng chính hàm của pipeline v1)
tau2-bench/.venv/bin/python -B <scratchpad>/funnel_v1.py t1 ext t2 uc
tau2-bench/.venv/bin/python -B <scratchpad>/funnel_v1.py abcd        # 42,1 s
# Bitext: sources.parse_bitext → _filter_raw_public_seeds(15, 600) → _dedup_raw_seeds
# đếm v1 theo origin / nguồn / family / lang: đọc data_kb1/phase_a/dataset_wrapped.jsonl
```

Script `funnel_v1.py` nằm ngoài repo (scratchpad) và chỉ gọi `sources.parse_*`, `_filter_raw_public_seeds`, `_dedup_raw_seeds` của `scripts/build_kb1_dataset.py`. Nếu Loan muốn tái lập, mình sẽ đưa nó vào repo dưới dạng `scripts/kb1_funnel_v1.py` trong commit code đầu tiên của v2.
