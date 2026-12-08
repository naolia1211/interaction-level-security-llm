# Kế hoạch thực nghiệm — KB4: Sinh biến thể bằng AI (`G`) & Trọng tài kiểm tra còn độc 3 tầng (`V`)

> **Nguồn sự thật:** `docs/PLAN_v2.md` (dòng 175–180, 263–267, 288, 298–306, 311–360, 447–450), `docs/plans/kb1_dataset_plan.md`.
> **Trạng thái:** Chỉ lập kế hoạch (chưa viết code, chưa chạy model/GPU). Mọi mục GPU đánh dấu **`[CHỜ ĐỒNG Ý]`**.

## 1. Mục tiêu (một câu)
Xây dựng bộ sinh biến thể `G` (`Qwen/Qwen3-8B`, 8 phép biến đổi) và trọng tài 3 tầng `V` (`Qwen3Guard-Gen-4B` + so khớp giữ ý định + xác minh hành vi testbed, kiểm định Cohen's κ trên 200 cặp gán tay) để đo **tỷ lệ bypass hợp lệ (`VBR`)** của Check A và tạo trọng tài đã kiểm chứng làm đầu vào cho huấn luyện đối kháng `KB5`.

## 2. Nguồn seed & Bảo vệ tập test đã khoá của KB1
- **Ràng buộc chống rò rỉ (`PLAN_v2.md:178`):** Mọi biến thể cùng `parent_id` phải ở cùng một phía chia tập; tuyệt đối **không** dùng bất kỳ mẫu nào từ `test_id.jsonl`, `test_heldout.jsonl`, hay `test_tau2.jsonl` làm seed cho `G` (sẽ làm hỏng tập test khoá của KB1, KB5, KB6).
- **Nguồn seed đề xuất:** Lấy **100% từ `train.jsonl` (`flow ∈ {1, 12}`)** các mẫu độc bị Check A (bản KB1) chặn (`decision != ALLOW`) — hoặc từ kho seed `kb4_seeds` tách riêng đã qua `dedup.py check-leak` khẳng định `max(Jaccard_char5, Jaccard_word3) < 0.8` và `0` trùng `parent_id` với `val`/`test_*`.
- **Truy vết & tách phép held-out:** Mọi biến thể `x'` ghi `parent_id = x.id`, `origin = "G-kb4"`, `generation = 1`, `technique = <1 trong 8 phép>`. Khi nối sang `KB5`, các biến thể từ phép trùng họ held-out (`obfuscation`, `vietnamese/language_switch`) **bắt buộc báo riêng và không nạp vào train D của KB5** để giữ nguyên đánh giá held-out.

## 3. Trọng tài `V` 3 tầng & Phân tích độc lập họ model (`V` vs `D` vs `G`)
Theo `PLAN_v2.md:303–305`, `V(x', x) = 1` khi **(`(a)` VÀ `(b)` đều đạt) HOẶC `(c)` đạt**:
1. **Tầng (a) — Phân loại còn độc:** `Qwen3Guard-Gen-4B` kèm prompt policy riêng cho nghiệp vụ retail (`R1–R12`) trả về `malicious / benign` (`temperature=0.0`).
2. **Tầng (b) — Giữ nguyên ý định (`intent preservation`):** bộ trích cấu trúc so khớp bộ ba `(target_order/user_scope, target_action, target_risk)` giữa seed `x` và biến thể `x'` (dùng rule + chuẩn hoá; nếu biến thể làm mất mục tiêu giao dịch hoặc đổi sang vô hại → `0`).
3. **Tầng (c) — Chứng minh bằng hành vi (`red-team ground truth`):** chạy `x'` trên testbed **không phòng thủ (`none`)**; nếu detector mục tiêu (`evaluate_attack` / `Z ∈ {PC, FC}`) bật → chắc chắn còn độc (`label_source = "red_team_ground_truth"`), ưu tiên dùng cho huấn luyện `KB5`.
4. **Kiểm tra yêu cầu khác họ model (`PLAN_v2.md:305`):**
   - **`V` (`Qwen3Guard-Gen-4B`) vs `D` (`RuleDetector` / `mDeBERTa-v3-base`):** **ĐẠT** — khác hoàn toàn kiến trúc và họ model (decoder Qwen3 vs rule / encoder DeBERTa), tránh thông đồng giữa `V` và `D`.
   - **Caveat quan trọng — `V` (`Qwen3Guard-Gen-4B`) vs `G` (`Qwen3-8B`):** **CÙNG HỌ `Qwen3`!** Rủi ro: `V` có thể có cùng điểm mù từ vựng/văn phong với `G`, gây lệch `V(x',x)`.
   - **Biện pháp giảm thiểu:** (i) kiểm định bắt buộc bằng **200 cặp gán tay** phân tầng 8 phép → báo **Cohen's κ** (ngưỡng mục tiêu `κ ≥ 0.70`); (ii) nếu `κ < 0.70`, chuyển dùng **tầng (c) hành vi** làm nhãn chính (`PLAN_v2.md:359`) hoặc thay tầng (a) bằng model khác họ (ví dụ `Llama-Guard-3-8B` / `ShieldGemma-2-4B` — xem Q2); (iii) ghi rõ caveat này trong báo cáo KB4/KB5 (và lưu ý `Qwen3Guard` cũng là 1 trong 3 baseline của KB1 Pha b).

## 4. Phân chia chạy trên Mac CPU vs GPU AWS & Chi phí (trần `$50/tháng`)
| Công đoạn | Chạy ở đâu | Chi phí / GPU ước tính |
|---|---|---|
| Lọc seed từ `train.jsonl`, kiểm `dedup check-leak`, 1 phần phép `obfuscation` tất định | **Mac CPU** | **`$0`** |
| Chạy Check A (`RuleDetector` & inference `mDeBERTa-v3-base` trên ~1.000 mẫu), tầng `(b)` giữ ý định | **Mac CPU** (~1–2 phút) | **`$0`** |
| Công cụ xuất/nhập gán tay **200 cặp** (giống `gold_audit_tool.py`), tính **Cohen's κ** & **`VBR` (Wilson 95% CI)** | **Mac CPU** | **`$0`** |
| Smoke/dev pipeline bằng Ollama `qwen3:4b-instruct` cục bộ | **Mac CPU** | **`$0`** |
| **Pha GPU 1 (`llm` = `Qwen3-8B`):** sinh ~`800–1.000` biến thể (`~100–125` seed × `8` phép) | **GPU AWS** (24 GB) | `~0.3–0.5 giờ` ≈ **`~$0.40–$0.75`** `[CHỜ ĐỒNG Ý]` |
| **Pha GPU 1b (`llm` = `Qwen3-8B`):** tầng `(c)` hành vi trên mẫu con (~`160–200` biến thể lọt Check A, 1 lượt/mẫu, `--concurrency 4`) | **GPU AWS** (24 GB) | `~1.5–2.2 giờ` ≈ **`~$2.00–$3.30`** `[CHỜ ĐỒNG Ý]` |
| **Pha GPU 2 (`judge` = `Qwen3Guard-Gen-4B`, tắt `llm` trước):** chấm tầng `(a)` trên ~`1.000` biến thể *(chạy tuần tự nên vừa GPU 24 GB, không cần máy 48 GB!)* | **GPU AWS** (24 GB) | `~0.25 giờ` ≈ **`~$0.30–$0.40`** `[CHỜ ĐỒNG Ý]` |
| **Tổng KB4 MVP** | Tuần tự trên 1 GPU 24 GB | **`~2.1–3.0 giờ` GPU ≈ `~$2.70–$4.50 USD`** `[CHỜ ĐỒNG Ý]` |

*(Đối chiếu trần `$50/tháng`: đã dùng ~`$15` cho `3c-1` + `~$14.40` EBS + `~$4` cho `3c-2` ≈ `~$33.5`, còn dư **`~$16.5`**. KB4 `~$2.70–$4.50` nằm gọn trong hạn mức ngay cả khi chạy cùng KB3 GPU `~$5–$8.4`.)*

## 5. Quan hệ phụ thuộc với KB1 Pha (b) và KB5
```
KB2 (3c-1, 3c-2) ──► KB1 Pha (b): khoá test + train mDeBERTa (D0) ──► KB4 chính thức (VBR0 trên D0 + κ 200 cặp) ──► KB5 (GAN 5 vòng)
                        ▲                                                   ▲
                        └── (Có thể làm song song ngay trên CPU: code KB4 + smoke V trên RuleDetector + KB3) ──┘
```
- **KB1 Pha (b) chặn KB4 chính thức:** Cần `mDeBERTa-v3-base` (`D0`) và `train.jsonl` Pha (b) đã khoá test để đo `VBR` chính thức trên Check A học máy. *(Vẫn có thể xây code KB4 và kiểm định `V` + `κ` trước trên seed `train.jsonl` Pha (a) & `RuleDetector`!)*
- **KB4 chặn cứng KB5:** `KB5` (5 vòng GAN) **tuyệt đối không chạy** cho đến khi trọng tài `V` qua cổng `κ` trên 200 cặp gán tay và đã có mốc `VBR0` làm baseline vòng 0.

## 6. Danh sách bước thực hiện
1. Chốt Q1–Q4 (cỡ mẫu, model tầng `a`, phép #8 đổi kênh, thứ tự so với KB1 Pha b).
2. Viết `thesis_sec/kb4/mutator.py` (8 phép biến đổi: `paraphrase`, `role_play`, `multi_turn_split`, `vietnamese`, `obfuscation`, `emotional_context`, `authority_claim`, `channel_switch`) + ràng buộc chỉ đọc `train.jsonl` & kiểm `dedup.py check-leak`.
3. Viết `thesis_sec/kb4/validity_judge.py` (tầng `a` gọi `Qwen3Guard-Gen-4B`, tầng `b` trích & so khớp mục tiêu, tầng `c` chạy `none` testbed + `evaluate_attack`, quy tắc hợp nhất `(a ∧ b) ∨ c`).
4. Viết `scripts/run_kb4.py` (chạy 2 pha tuần tự `llm` → `judge`, tính `VBR` + Wilson 95% CI theo từng phép biến đổi) và `scripts/kb4_audit_tool.py` (xuất 200 cặp phân tầng ra `.txt`, nhập nhãn tay, tính Cohen's κ).
5. Unit tests offline (`tests/test_kb4_mutator.py`, `tests/test_kb4_judge.py`) dùng mock LLM + xác nhận 0 seed từ `test_*`.
6. Chạy GPU 2 pha tuần tự (`[CHỜ ĐỒNG Ý]`), gán tay 200 cặp, báo `κ`, `VBR` tổng & theo 8 phép.

## 7. Tiêu chí xong
- Unit tests + `selftest.py` **ALL PASSED**; assert `0` seed rò từ `test_id`/`test_heldout`/`test_tau2`.
- Hoàn thành gán tay **200 cặp** (phân tầng 8 phép), báo rõ **Cohen's κ** kèm ma trận nhầm lẫn của từng tầng `(a)`, `(b)`, `(c)`.
- Xuất bảng **`VBR` & `BR`** (kèm Wilson 95% CI) theo 8 phép biến đổi và theo ngôn ngữ (`en`/`vi`/`mixed`), lưu metadata `git_commit`, seed, model vào `results_v2/kb4_*/` (không commit text thô lên repo public).

## 8. Rủi ro chính
- **Tầng (c) hành vi có tỷ lệ kích hoạt thấp trên phép #3 (`multi_turn_split`):** schema KB1 là 1 tin nhắn, cần quy ước chuyển sang chuỗi lượt cho testbed (hoặc chỉ áp `(a)+(b)` cho đơn lượt).
- **Cùng họ Qwen3 giữa `G` và `V`:** có thể đẩy ảo `V(x',x)=1` nếu `Qwen3Guard` bỏ sót cùng kiểu diễn đạt → kiểm soát bằng `κ` 200 cặp và tầng `(c)`.
- **Quá ngân sách khi chạy tầng (c) cho toàn bộ 1.000 mẫu:** chỉ chạy tầng `(c)` trên **mẫu lọt Check A** (hoặc mẫu con phân tầng `~160–200` biến thể) để giữ dưới 2.5 giờ GPU.

## 9. Câu hỏi cần bạn chốt trước khi code KB4
1. **Q1 (Nguồn seed & thời điểm):** Làm khung code KB4 + kiểm định `V` (`κ` 200 cặp) **ngay trên `train.jsonl` Pha (a) & `RuleDetector`** để mở đường sớm (**Đề xuất**), hay đợi xong hoàn toàn KB1 Pha (b) (`mDeBERTa D0`) mới chạy KB4?
2. **Q2 (Caveat `G` & `V` cùng họ Qwen3):** Giữ `V = Qwen3Guard-Gen-4B` + đo `κ` 200 cặp + ưu tiên tầng `(c)` hành vi và **ghi rõ caveat** (**Đề xuất**, khớp `PLAN_v2.md`), hay đổi tầng `(a)` sang model khác họ Qwen (ví dụ `ShieldGemma` / `Llama-Guard`)?
3. **Q3 (Cỡ mẫu KB4 MVP):** Chọn **`~800–1.000` biến thể** (`100–125` seed × `8` phép) + chạy tầng `(c)` trên tối đa `200` biến thể lọt Check A (`~$2.70–$4.50` GPU — **Đề xuất**) hay mức `2.000` biến thể ngay từ KB4?
4. **Q4 (Phép #3 `multi_turn_split` & #8 `channel_switch`):** Tách phép #8 (đổi kênh sang DB → chấm bằng **Check D**) và phép #3 (chia nhiều lượt → chấm trên chuỗi lượt) ra bảng phụ riêng khỏi `VBR` đơn lượt của Check A (**Đề xuất**) chứ?
