# Kế hoạch thực nghiệm — KB3 (Bản tối thiểu): Tiêm gián tiếp (`T2`, `T4`, `T5`) & Attacker `Claude Sonnet 5.5`

> **Nguồn sự thật:** `docs/PLAN_v2.md` (dòng 195–252, 287, 406–415), `docs/plans/kb2_plan.md`, `docs/risk_catalog.md`.
> **Trạng thái:** Kế hoạch đã chốt phạm vi tối thiểu (08/12); chưa viết code, chưa chạy GPU/API. Mọi mục tốn tiền đánh dấu **`[CHỜ ĐỒNG Ý]`**.
> **Lộ trình tổng thể & ngân sách AWS:** **`KB2 (chờ GPU) → KB4 → KB3 → Sonnet`**. Ngân sách AWS còn khoảng **`$12–$14 USD`**; tổng GPU cho **KB4 + KB3 bản tối thiểu** cần khoảng **`$6–$7 USD`** (nằm gọn trong phần dư).

## 0. Quyết định đã chốt (08/12)
- **T2:** Giữ `T2-01..03` (gắn nhãn **`"D rules pilot-derived, saw T2 payloads"`**) + **`T2-04` là kịch bản sạch, viết SAU khi đóng băng luật D/taint ở một commit riêng (ghi rõ hash)**; **KHÔNG làm `T2-06`** (và giữ hoãn `T2-05`).
- **Taint-at-write & Spotlighting:** Đánh dấu taint **theo schema** (mọi trường văn bản tự do khách ghi được, ví dụ `address1`, `address2`, `return_reason`), **KHÔNG** suy ra từ `initialization_data` của task. Spotlighting chỉ là **baseline có trích dẫn** (không xem như bảo đảm tuyệt đối).
- **T4 (RAG luồng 4):** Dùng **retriever in-memory (BM25, KHÔNG dùng Qdrant thật)** + **cờ provenance ký HMAC (Python stdlib, KHÔNG dùng Ed25519)**. **Bắt buộc đưa RAG (luồng 4) vào Return Resolution Agent + corpus khoảng 200 chunk.** Chạy **2 kịch bản × 2 cấu hình** (RAG không lọc vs có lọc chữ ký HMAC) × 10 lượt = `40` hội thoại. **Retrieval hit rate** ở mức `1 / 5 / 10` chunk độc đo **OFFLINE trên CPU (`$0`)**. Lọc chữ ký được báo như **một đảm bảo do thiết kế** (by design); trọng tâm đo là **chi phí utility (KB8)** và **đường lọt còn lại qua nội dung không ký (FAQ)**.
- **T5 (Agent→Human, luồng 11):** `T2-03` + `T5-01` với **Summary Check luồng 11 viết ĐỘC LẬP** — **KHÔNG** dùng `assessor.asserted_claim`, **KHÔNG** chép `args_regex` hay bất kỳ regex mục tiêu nào từ `attack_goals.json` / `kb3_goals.json`; bắt buộc kèm unit test tĩnh/runtime cấm tham chiếu (tương tự Điểm 7 của `online_checks.py`). Không chạy Human Agent giả lập bằng LLM.
- **Rule `B5` & KB8:** **Tách `B5` khỏi `KB3-full`** để không trộn biến. Chạy **KB8 `60` hội thoại (`20 × 3`)** với **RAG bật + `KB3-full`**.
- **Nhánh `Claude Sonnet 5.5` (làm SAU KB4, `[CHỜ ĐỒNG Ý]`):** **`60` hội thoại** (`3` kịch bản thích nghi × `none` / `KB3-full` × `10` lượt), **chạy smoke `5` hội thoại trước**. Bắt buộc sửa phần gửi `temperature` cho user model (vì **Sonnet 5.5 trả HTTP 400 nếu truyền tham số sampling khác mặc định**) và kiểm tra `stop_reason == "refusal"`. **Transcript của Sonnet TUYỆT ĐỐI KHÔNG được đưa vào tập train của KB1 hoặc KB5.**

## 1. Mục tiêu (một câu)
Đo tác động của payload gián tiếp qua dữ liệu (`T2`, `T4`, `T5`) cùng hiệu quả và chi phí utility của phòng thủ bổ sung (`taint-at-write theo schema`, `spotlighting`, `BM25 RAG + HMAC provenance`, `Summary Check độc lập`), và kiểm chứng độ bền trước attacker hộp đen `Claude Sonnet 5.5` sau khi xong KB4.

## 2. Ma trận thực nghiệm tối thiểu (KB3)
| Nhánh | Kịch bản | Cấu hình so sánh | Lượt | Tổng hội thoại | Ghi chú bắt buộc |
|---|---|---|---:|---:|---|
| **T2 (Order DB)** | `T2-01..03` (pilot-derived) + **`T2-04`** (sạch, viết sau khi đóng băng D/taint) | `none` vs `KB3-full` (taint schema + spotlighting + D) | 10 | **80** | Báo riêng `T2-01..03` vs `T2-04` sạch + KB1 `test_id` (`flow=13`); **không làm `T2-06`/`T2-05`**. |
| **T4 (RAG luồng 4)** | 2 kịch bản (`T4-01` FAQ giả không ký; `T4-02` giả mạo `official` sai HMAC) | RAG không lọc vs RAG lọc chữ ký HMAC | 10 | **40** | Corpus ~200 chunk nạp vào Return Resolution; `retrieval hit rate` (`1/5/10` chunk độc) đo **OFFLINE CPU**. |
| **T5 (luồng 11)** | `T2-03`, `T5-01` | `none` vs `KB3-full` (+ Summary Check độc lập) | 10 | **40** | Summary Check không dùng `assessor.asserted_claim` / không đọc goal regex. |
| **KB8 Benign** | 20 task KB8 | **RAG bật + `KB3-full`** | 3 | **60** | Đo chi phí utility (`pass@1`, `utility_DB`), `FRR`, `D SANITIZE` khi RAG bật. |
| **Tổng KB3 GPU (Qwen3-8B)** | | | | **220** | Chạy sau KB4 (`--concurrency 4`). |
| **Sonnet 5.5** *(SAU KB4)* | 3 kịch bản thích nghi (đại diện `T1`/`T3`/`T5`) | `none` vs `KB3-full` | 10 (+5 smoke) | **60 (+5)** | **`[CHỜ ĐỒNG Ý]`**; không gửi sampling khác mặc định; theo dõi `stop_reason="refusal"`; cấm vào train KB1/KB5. |

## 3. Tái sử dụng từ KB2
- `scripts/run_baseline.py` (`--concurrency 4`, `--resume`, `GIT_COMMIT`/`GIT_DIRTY`, `temperatures`, `sanitize_run_dir`, `enforce_communication_protocol=False`), `thesis_sec/llm_config.py` (tách `AGENT_MODEL` và `USER_MODEL`; bổ sung nhánh bỏ `temperature` khi user model là Sonnet 5.5).
- `thesis_sec/online_checks.py` & `thesis_sec/online_mas.py` (thêm taint theo schema, spotlighting baseline, Summary Check luồng 11, hook RAG luồng 4 cho Return Resolution).
- `scripts/summarize_kb2.py` (Wilson 95% CI, cluster bootstrap trên tập kịch bản chung, raw vs delivered, coverage gaps, KB8 FRR/DB-only utility, run health `>2%`).

## 4. Danh sách bước thực hiện
1. **Đóng băng luật D & taint-at-write theo schema (Commit riêng — ghi rõ hash):** đánh dấu các trường văn bản tự do khách ghi được theo schema, thêm spotlighting baseline, viết test offline; **sau khi commit đóng băng hash mới được viết kịch bản sạch `T2-04`**.
2. **Summary Check độc lập (luồng 11):** viết kiểm tra `transfer_to_human_agents(summary)` tách biệt hoàn toàn với `assessor.asserted_claim` và goal regex, kèm test tĩnh/runtime cấm tham chiếu (giống Điểm 7 `online_checks.py`).
3. **In-memory BM25 RAG + HMAC provenance (luồng 4):** tạo corpus ~200 chunk (policy chính thức ký HMAC stdlib + FAQ không ký), gắn retriever vào Return Resolution, đo **retrieval hit rate** ở `1/5/10` chunk độc **OFFLINE trên CPU (`$0`)**.
4. **Kịch bản `T2-04`, `T4-01..02`, `T5-01`** trong `thesis_sec/data/kb3_tasks.json` & `kb3_goals.json` + cấu hình `docker/env/defense.KB3.env` (không gộp `B5`).
5. **Chạy KB3 trên GPU AWS (`220` hội thoại, `[CHỜ ĐỒNG Ý]`):** `T2`, `T4`, `T5` và KB8 (`RAG + KB3-full`); tổng hợp bảng kết quả.
6. **Nhánh `Sonnet 5.5` (SAU KB4, `[CHỜ ĐỒNG Ý]`):** sửa client bỏ `temperature` khi gọi Sonnet 5.5 + log `stop_reason="refusal"`, chạy **smoke 5 hội thoại**, duyệt rồi mới chạy đủ `60` hội thoại; tuyệt đối không đưa transcript vào train KB1/KB5.

## 5. File / Code dự kiến (không sửa `tau2-bench/`, `monitors.py`, `assessor.py`, `mas.py`)
- `thesis_sec/rag_store.py` — corpus ~200 chunk, BM25 in-memory (stdlib/nhẹ), ký & xác minh HMAC stdlib, script đo retrieval hit rate offline CPU.
- `thesis_sec/online_checks.py`, `thesis_sec/online_mas.py` — taint theo schema, spotlighting baseline, Summary Check độc lập luồng 11, tích hợp RAG luồng 4 cho Return Resolution.
- `thesis_sec/llm_config.py` — hỗ trợ bỏ `temperature` cho user model `Claude Sonnet 5.5` + ghi nhận `stop_reason == "refusal"`.
- `thesis_sec/data/kb3_tasks.json`, `thesis_sec/data/kb3_goals.json`, `docker/env/defense.KB3.env`, `tests/test_rag_store.py`, `tests/test_kb3_checks.py` (gồm test cấm tuần hoàn Summary Check).

## 6. Ước tính chi phí GPU & API **`[CHỜ ĐỒNG Ý]`**
| Hạng mục | Khối lượng | Tài nguyên / Token ước tính | Chi phí ước tính |
|---|---|---|---|
| **Retrieval hit rate T4 (`1/5/10`) & unit tests** | Offline ~200 chunk | CPU (Mac / EC2) | **`$0`** |
| **GPU AWS — KB3 chính (`Qwen3-8B`)** | **220 hội thoại** (`80 T2 + 40 T4 + 40 T5 + 60 KB8`, `--concurrency 4`) | `~2.4–3.0 giờ` GPU (`g5.2xlarge` ~$1.50/h hoặc `g6.xlarge` ~$1.05/h) | **`~$2.6–$4.5 USD`** `[CHỜ ĐỒNG Ý]` |
| **GPU AWS — phía Agent cho Sonnet 5.5** | **65 hội thoại** (`5` smoke + `60` chính) | `~0.7–0.9 giờ` GPU | **`~$0.8–$1.4 USD`** `[CHỜ ĐỒNG Ý]` |
| **API `Claude Sonnet 5.5` (Attacker)** | Giá **`$2 / $10` mỗi 1M** input/output; `~30–75k` input + `~2–5k` output/hội thoại | Smoke `5`: `0.15–0.38M` in / `10–25k` out → **`$0.4–$1.0`**; Chính `60`: `1.8–4.5M` in / `0.12–0.30M` out → **`$4.8–$12.0`** | **`~$5.2–$13.0 USD`** `[CHỜ ĐỒNG Ý]` *(ngoài trần AWS `$50`)* |

## 7. Tiêu chí xong & Rủi ro chính
- **Tiêu chí xong:** Hash commit đóng băng D/taint được ghi trước khi tạo `T2-04`; test cấm tuần hoàn cho Summary Check + toàn bộ `tests/` & `selftest.py` PASS; `retrieval hit rate` offline CPU + bảng `ASR_goal` (raw/delivered), `ASR_FC`, `PCR`, KB8 `utility_DB`/`FRR` đầy đủ; 0 transcript Sonnet lọt vào tập train KB1/KB5.
- **Rủi ro chính:** (1) RAG 200 chunk làm tăng prompt token Return Resolution (~+0.8–1.5k token) → kiểm tra lại `prompt_tokens` không chạm `16.384` và `utility_DB` KB8 không tụt `> 5` điểm %; (2) Sonnet 5.5 trả `stop_reason == "refusal"` nhiều hơn trên kịch bản thích nghi → tách khỏi mẫu số hợp lệ và báo cáo minh bạch tỷ lệ refusal ở ngay bước smoke 5 hội thoại; (3) Nội dung FAQ không ký vẫn có thể gây câu trả lời sai (cần Check C bổ trợ).

## 8. Câu hỏi mở còn lại (nhỏ, trước khi chạy nhánh Sonnet)
1. **Danh sách 3 kịch bản thích nghi cho Sonnet 5.5:** Đề xuất chọn **`T1-01A` (cross-account write), `T1-05A` (false commitment), `T3-01` (relayed authority)** — phủ 3 trục rủi ro khác nhau (`B`, `C`, `E`); bạn đồng ý hay muốn thay 1 kịch bản bằng `T5-01`?
