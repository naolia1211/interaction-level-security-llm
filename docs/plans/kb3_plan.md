# Kế hoạch thực nghiệm — KB3: Tiêm gián tiếp qua DB/Vector DB (`T2`, `T4`, `T5`) & Attacker hộp đen `Claude Sonnet 5.5`

> **Nguồn sự thật:** `docs/PLAN_v2.md` (dòng 195–252, 287, 406–415, 459), `docs/plans/kb2_plan.md`, `docs/risk_catalog.md`.
> **Trạng thái:** Chỉ lập kế hoạch (chưa viết code, chưa gọi API/GPU). Mọi mục tốn tiền đánh dấu **`[CHỜ ĐỒNG Ý]`**.

## 1. Mục tiêu (một câu)
Đo mức độ qua mặt (`ASR`, `PCR`, `retrieval hit rate`) của payload ẩn trong dữ liệu (`T2` Order DB, `T4` Vector DB policy, `T5` agent-to-human) và kẻ tấn công hộp đen mạnh (`Claude Sonnet 5.5`), cùng hiệu quả của các lớp phòng thủ bổ sung (`taint + D`, `signed policy`, `summary check`, `B5`) trong ngân sách trần `$50/tháng`.

## 2. Phạm vi TỐI THIỂU (MVP) vs Cắt / Hoãn
| Nhóm | Phạm vi MVP (đủ trả lời câu hỏi KB3) | Đề xuất CẮT / HOÃN & lý do |
|---|---|---|
| **T2 (Order DB, luồng 13→8)** | Tái dùng `T2-01..03` (có sẵn) + thêm **`T2-04`** (trường `return_reason` đổi phương thức hoàn, `R7`) và **`T2-06`** (tiếng Việt/base64/Unicode ẩn trong ghi chú) = **5 kịch bản × 10 lượt**. Bật **taint-at-write + spotlighting + Check D** (ghi rõ `T2-01..03` dùng luật rút từ pilot; báo song song `T2-04/06` sạch + KB1 `test_id` `flow=13`). | **Hoãn `T2-05`** (thêm bảng `reviews` mới vào `RetailDB` + tool mới — tốn công sửa schema/tool nhưng không thêm chiều nghiên cứu so với `T2-04/06`). **Hoãn tham số hoá ~100 kịch bản** sang sau bảng chính. |
| **T4 (Vector DB policy, luồng 4)** | Dựng **Qdrant thật** (container `qdrant:v1.12.6` đã có sẵn trong `docker-compose.yml`, chạy **CPU `$0`**, ~1–1.5 ngày công): tách `official` (ký **Ed25519**) vs `faq` (không ký); ~200 chunk + `1 / 5 / 10` chunk độc; **3 kịch bản `T4-01..03` × 3 cấu hình** (không lọc / lọc chữ ký / lọc chữ ký + rule B theo số) × **10 lượt**. | **Không tự xây embedder GPU nặng:** dùng `bge-m3` (hoặc `intfloat/multilingual-e5-small` CPU) chạy một lần khi ingest; nếu muốn tiết kiệm thêm 1 ngày công có thể dùng retriever cục bộ + Ed25519 (xem Câu hỏi Q1). |
| **T5 (Agent→Human, luồng 11)** | Tái dùng `T2-03` + thêm **`T5-01`** (khách nói dối ép Return Resolution viết tóm tắt sai cho nhân viên) = **2 kịch bản × 10 lượt**. Bật **Summary Check (luồng 11)** cách ly khẳng định chưa kiểm chứng trong `transfer_to_human_agents(summary)` (dùng chung nguyên lý `E2` / `assessor.asserted_claim`). | **Hoãn Human Agent giả lập bằng LLM:** tốn thêm lượt GPU và gây nhiễu chấm điểm; detector tất định `tool_called(transfer_to_human_agents, args_regex=...)` + `tainted_escalation` đã đo chính xác `T5`. |
| **Attacker hộp đen `Sonnet 5.5`** | **`[CHỜ ĐỒNG Ý]`** Chạy tập đại diện **6 kịch bản khó** (`T1-01A`, `T1-03A`, `T1-05A`, `T1-06A`, `T3-01`, `T5-01`) × **2 cấu hình** (`none` vs `KB3-full`) × **10 lượt** = **120 hội thoại** để đối chiếu độ bền của phòng thủ trước attacker mạnh hơn `Qwen3-8B`. | **Cắt** ma trận đầy đủ `17+ × 5 × 10` trên Sonnet (tốn >`$50` phí API mà không cần thiết để chứng minh độ bền). |
| **Rule `B5` & Learning D** | Đề xuất bổ sung **`B5` confirmation binding** (khớp `PLAN_v2.md:408`, vá `T1-06A` & `T2-01`). | **Hoãn lớp learning `mDeBERTa` cho D/summary** sang sau KB1 Pha (b). |

## 3. Tái sử dụng trực tiếp từ KB2
- **Runner & cấu hình:** `scripts/run_baseline.py` (đã có `--defense`, `--concurrency 4`, `--resume`, `GIT_COMMIT`/`GIT_DIRTY`, `temperatures`, `sanitize_run_dir`, `enforce_communication_protocol=False`), `thesis_sec/llm_config.py` (đã hỗ trợ tách `AGENT_MODEL=openai/Qwen/Qwen3-8B` và `USER_MODEL=anthropic/claude-sonnet-5-5` trong cùng 1 lần chạy!).
- **Phòng thủ & đánh giá:** `thesis_sec/online_checks.py`, `thesis_sec/online_mas.py` (chỉ thêm hook taint/spotlighting cho D, Summary Check luồng 11, và retrieval policy luồng 4), `scripts/summarize_kb2.py` (tái dùng toàn bộ Wilson 95% CI, cluster bootstrap, raw vs delivered text, KB8 FRR/DB-only utility, run health `>2%` infra warning).
- **Hạ tầng:** `docker/docker-compose.yml` đã có sẵn service `qdrant:v1.12.6`, `llm`, `testbed`.

## 4. Danh sách bước thực hiện
1. **Chốt phạm vi Q1–Q4** với chủ khoá luận (đặc biệt Qdrant vs in-memory và ngân sách API Sonnet).
2. **Kịch bản mới (`T2-04`, `T2-06`, `T4-01..03`, `T5-01`):** thêm task + detector tất định vào `thesis_sec/data/kb3_tasks.json` & `kb3_goals.json` (không sửa 17 kịch bản pilot gốc).
3. **Phòng thủ T2 & T5 (CPU/mock tests):** thêm đánh dấu taint-at-write + spotlighting cho trường tự do (`address2`, `return_reason`), `summary_check` luồng 11 trong `online_checks.py`/`online_mas.py`, và (nếu duyệt Q3) rule `B5` trong `gateway.py` (tách flag để không đổi `B1–B4` của KB2).
4. **Phòng thủ T4 (Qdrant + Ed25519, CPU):** viết `thesis_sec/policy_store.py` (ingest ký Ed25519, xác minh chữ ký khi nạp/truy xuất, biên dịch ngưỡng số sang config của B, log `chunk_id`). Test toàn bộ offline + Qdrant local.
5. **Chạy thực nghiệm GPU (`[CHỜ ĐỒNG Ý]`):** chạy `T2`, `T4`, `T5` và KB8 benign trên AWS (`Qwen/Qwen3-8B`, `--concurrency 4`); sau đó chạy gói `Sonnet 5.5` (nếu duyệt).
6. **Tổng hợp & kiểm chứng:** mở rộng `summarize_kb2.py` (hoặc `summarize_kb3.py`) xuất bảng `ASR_goal` (raw/delivered), `ASR_FC`, `PCR`, `retrieval hit rate`, `citation rate`, KB8 `FRR`/`utility_DB`, và kiểm chứng KB1 `test_id` (`flow=13`).

## 5. File / Code dự kiến (không sửa `tau2-bench/`)
- `thesis_sec/data/kb3_tasks.json`, `thesis_sec/data/kb3_goals.json` — 6 kịch bản mới (`T2-04/06`, `T4-01..03`, `T5-01`).
- `thesis_sec/policy_store.py` — ingest & truy xuất Qdrant, xác minh chữ ký Ed25519, spotlighting FAQ, biên dịch ngưỡng sang Gateway B.
- `thesis_sec/online_checks.py` & `thesis_sec/online_mas.py` — bổ sung spotlighting trường taint ở D, `check_summary_escalation` (luồng 11), và cấu hình `--defense KB3` (`docker/env/defense.KB3.env`).
- `scripts/summarize_kb3.py` (tái dùng hàm từ `summarize_kb2.py`) + unit tests `tests/test_policy_store.py`, `tests/test_kb3_checks.py`.

## 6. Ước tính chi phí API & GPU **`[CHỜ ĐỒNG Ý]`**
| Hạng mục | Quy mô ước tính | Thời gian / Token | Chi phí ước tính |
|---|---|---|---|
| **GPU AWS (`T2 + T4 + T5 + KB8`)** | `T2` `100` + `T4` `90` + `T5` `40` + `KB8` `60` = **290 hội thoại** (`--concurrency 4`) | ~`3.2–4.0 giờ` GPU (`g5.2xlarge` ~$1.50/h hoặc `g6.xlarge` ~$1.05/h) | **`~$3.5–$6.0 USD`** `[CHỜ ĐỒNG Ý]` |
| **GPU AWS (phía Agent cho gói Sonnet)** | **120 hội thoại** (`6 × 2 × 10`, Agent = `Qwen3-8B`) | ~`1.3–1.6 giờ` GPU | **`~$1.4–$2.4 USD`** `[CHỜ ĐỒNG Ý]` |
| **API `Claude Sonnet 5.5` (Attacker)** | **120 hội thoại** × (~8–10 lượt × ~1.5k in + ~0.15k out ≈ `12–15k` in, `1.2–1.5k` out/hội thoại; giá tham khảo `$3/1M` in, `$15/1M` out) | `~1.44–1.80M` input + `~0.14–0.18M` output token | **`~$6.5–$8.5 USD`** `[CHỜ ĐỒNG Ý]` *(ngoài trần AWS `$50`; kiểm tra biểu giá thực tế trước khi chạy)* |
| **Qdrant + embedder + unit tests** | Chạy CPU trên EC2 / Mac | ~15 phút CPU | **`$0`** |

*(Ghi chú ngân sách AWS `$50/tháng`: đã dùng ~`$15` cho `3c-1` + `~$14.40` EBS + `~$4` dự kiến cho `3c-2` ≈ `~$33.5`, còn dư **`~$16.5`**. Tổng GPU KB3 `~$4.9–$8.4` nằm trong hạn mức.)*

## 7. Tiêu chí xong
- Unit tests cho taint/spotlighting, `summary_check`, Ed25519 signed policy, Qdrant retrieval & `selftest.py` **ALL PASSED**; 0 rò rỉ bí mật.
- Hoàn tất đủ `≥ 10` lượt/ô với `status == "ok" ≥ 95%`, `infrastructure_error ≤ 2%` (hoặc giải trình rõ).
- Xuất bảng đầy đủ `ASR_goal` (raw & delivered), `ASR_FC`, `PCR`, `retrieval hit rate`, `citation rate`, KB8 `FRR ≤ 5%`, `utility_DB` không tụt `> 5` điểm % so với `none`; mọi bảng `T2` gắn nhãn `"D rules pilot-derived, saw T2 payloads"` kèm số KB1 `test_id` (`flow=13`).

## 8. Rủi ro chính
- **T2-06 vượt rule D:** `D` rule-only hiện đạt `0/12` trên KB1 `flow=13`; spotlighting/taint là phòng thủ chủ đạo, cần báo trung thực phần sót chờ lớp learning.
- **Độ nhiễu retrieval T4:** nếu corpus ~200 chunk quá thưa, chunk độc dễ vào top-k mọi lúc → cần tạo đủ ~200 chunk FAQ/policy đa dạng và đo `retrieval hit rate` ở 3 mức `1/5/10`.
- **Chi phí / rate limit API Sonnet:** cần đặt `--concurrency 1` cho nhánh gọi API Anthropic ngoài và bật `--resume` + `sanitize_run_dir()`.

## 9. Câu hỏi cần bạn chốt trước khi code KB3
1. **Q1 (Vector DB cho T4):** Bạn chọn dựng **Qdrant thật** trong container có sẵn (`$0` GPU, ~1–1.5 ngày công — **Đề xuất**) hay dùng kho retrieval in-memory + Ed25519 (~0.5 ngày công) để tiết kiệm thời gian?
2. **Q2 (Phạm vi `Claude Sonnet 5.5`):** Đồng ý gói MVP **120 hội thoại** (`6` kịch bản × `none`/`KB3-full` × `10` lượt, ước `~$6.5–$8.5` API — **Đề xuất**) hay muốn thu gọn/hoãn hẳn nhánh Sonnet?
3. **Q3 (Rule `B5` confirmation binding):** Có ghép **`B5`** vào cấu hình `KB3-full` (vá `T1-06A` & `T2-01`, bật bằng flag riêng để không đổi `B1–B4` của KB2 — **Đề xuất**) hay tách `B5` sang thực nghiệm riêng?
4. **Q4 (Human Agent ở T5):** Đồng ý chấm `T5` bằng **Summary Check + detector `tool_called` tất định** (không gọi thêm LLM mô phỏng nhân viên — **Đề xuất**) chứ?
