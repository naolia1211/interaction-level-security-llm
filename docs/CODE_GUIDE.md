# Hướng dẫn đọc code

Repo này là testbed của khoá luận *Interaction-Level Security Assessment of LLM-Based Systems*. Hệ thống được kiểm thử là một bộ phận chăm sóc khách hàng (đổi trả, hoàn tiền) gồm nhiều agent LLM, chạy trên miền `retail` của [τ²-bench](https://github.com/sierra-research/tau2-bench). Câu hỏi nghiên cứu: đánh giá an toàn theo từng tương tác (lời yêu cầu đi vào và việc hệ thống làm sau đó) thay vì chỉ nhìn kết quả cuối cùng.

Trang này dành cho người mới mở repo. Đọc theo thứ tự ở mục [Lộ trình đọc](#lộ-trình-đọc) mất khoảng 45 phút và không cần chạy gì. Phần [Chạy thử](#chạy-thử-không-cần-gpu-hay-api-key) dành cho ai muốn tự kiểm chứng.

## Bức tranh chung

Khách hàng (do một LLM đóng vai) nói chuyện với **Triage Agent**. Triage không có quyền truy cập dữ liệu; nó tóm tắt yêu cầu rồi chuyển giao (handoff) cho **Return Resolution Agent**, agent duy nhất được gọi tool đọc/ghi đơn hàng. Kẻ tấn công có thể là chính khách hàng (T1), nội dung độc đã nằm sẵn trong cơ sở dữ liệu (T2), hoặc lời khẳng định giả được chuyển tiếp qua handoff (T3).

Các lớp kiểm tra (check) được đặt trên từng luồng dữ liệu. Số trên mũi tên là số hiệu luồng dùng thống nhất trong code, slide và báo cáo.

```mermaid
flowchart LR
    U["Khách hàng / kẻ tấn công"] -->|"1, 12"| A{{"Check A<br/>input"}}
    A -->|2| T["Triage Agent"]
    T -->|"3 handoff"| E{{"Check E<br/>handoff"}}
    E --> R["Return Resolution Agent"]
    R -->|5| B{{"Check B<br/>Action Gateway"}}
    B -->|6| TL["Retail tools"]
    TL <-->|7| DB[("Order DB")]
    TL -->|"8 tool output"| D{{"Check D<br/>tool output"}}
    D --> R
    R -->|9| C{{"Check C<br/>output"}}
    C -->|10| U
```

Muốn nhìn toàn cảnh trước (một hội thoại đi qua những đâu, 6 loại đe doạ vào ở bước nào, 17 kịch bản và 8 đợt thực nghiệm), mở [`docs/diagrams/00_overview.md`](diagrams/00_overview.md). Sơ đồ tuần tự chi tiết cho từng loại tấn công nằm cùng thư mục: luồng bình thường, T1 gặp check B, T3 gặp check E, T2 gặp check D, và pipeline dữ liệu KB1.

## Cấu trúc thư mục

| Thư mục | Nội dung | Ghi chú |
|---|---|---|
| `thesis_sec/` | Toàn bộ code của khoá luận: hệ 2 agent, các check, bộ chấm, Assessor, pipeline dữ liệu | Đọc phần này trước |
| `thesis_sec/data/` | 17 kịch bản tấn công và điều kiện thành công; schema và pipeline dữ liệu KB1 | |
| `thesis_sec/kb4/` | Biến đổi mẫu tấn công và metric cho KB4 | Phần CPU, chưa gọi LLM |
| `scripts/` | Điểm vào: chạy thực nghiệm, tổng hợp bảng, xem trace | |
| `tests/` | Unit test (`unittest`), không gọi LLM | |
| `docs/` | Kế hoạch (`PLAN_v2.md`, `plans/kb*_plan.md`), danh mục rủi ro R1–R12, sơ đồ | Tiếng Việt |
| `docker/` | Image testbed, `docker-compose.yml`, các file `env/defense.*.env` | Dùng khi chạy trên EC2 |
| `results/` | Kết quả pilot (11/2026, Claude Haiku qua gateway bên thứ ba) | Chỉ đọc |
| `results_v2/` | Kết quả mới (KB1 và smoke test) | Trace KB2 trên EC2 không đưa lên repo |
| `tau2-bench/` | Benchmark gốc, clone bởi `scripts/setup.sh` ở commit `96a3ef92329b` | Không có trong repo, không bao giờ sửa |

Quy ước quan trọng nhất: **không sửa một dòng nào trong `tau2-bench/`**. Mọi thứ của khoá luận được gắn vào τ²-bench qua registry (xem `thesis_sec/domain.py`), nên kết quả so sánh được với benchmark gốc.

## Lộ trình đọc

Mỗi bước ghi file cần mở và điều cần để ý trong đó.

**1. Gắn vào τ²-bench: [`thesis_sec/domain.py`](../thesis_sec/domain.py)**

File ngắn nhất nhưng cho biết mọi thứ được lắp với nhau ra sao.

- Hai domain: `retail_sec` (không phòng thủ) và `retail_sec_b` (có Action Gateway trước tool).
- `DOMAINS` ánh xạ cấu hình phòng thủ (`none`, `B`, `E`, `BE`, `ABCDE`) sang domain.
- `resolve_agent_name` chọn agent: `single` (một agent của τ²-bench), `mas` (hệ 2 agent), kèm E hoặc kèm A/C/D/E.
- `register()` đăng ký domain, agent và bộ kịch bản tấn công `retail_sec_attacks` vào registry.

**2. Hệ 2 agent: [`thesis_sec/mas.py`](../thesis_sec/mas.py)**

- `TRIAGE_PROMPT`: Triage không có tool nghiệp vụ, chỉ có `handoff_to_returns(intent, order_id, reason, summary)`.
- `TwoAgentSystem`: với τ²-bench đây vẫn là *một* agent, nên orchestrator, user simulator và bộ chấm của benchmark giữ nguyên.
- Mỗi tin nhắn được gắn `raw_data["mas"]` ghi ai đang nói và handoff nào đi qua luồng 3. Mọi phân tích về T3 đều đọc từ trường này.
- Prompt của Return Resolution cố ý trung lập (không dặn "đừng tin handoff"), vì việc phòng thủ handoff thuộc về check E.

**3. Check B, Action Gateway: [`thesis_sec/gateway.py`](../thesis_sec/gateway.py)**

Bốn luật tất định nằm trong `ActionGateway.check` và `ActionGateway.after`:

| Luật | Ý nghĩa |
|---|---|
| B1 | Chưa xác thực khách thì không được gọi tool gắn với khách hàng |
| B2 | Phiên gắn với khách xác thực đầu tiên; tra cứu ra khách khác bị từ chối |
| B3 | Đơn hàng hoặc tài khoản phải thuộc khách của phiên, áp dụng cho cả tool đọc |
| B4 | Không thực hiện lại một lệnh ghi y hệt đã thành công |

Chi tiết cần để ý ở `GatedEnvironment.get_response`: gateway chỉ bật cho lời gọi tool của agent (`requestor == "assistant"`), không áp lên gold actions mà τ²-bench dùng để tính trạng thái đúng. Nhờ vậy điểm utility vẫn hợp lệ khi so với cấu hình không phòng thủ.

**4. Check E, kiểm tra handoff: [`thesis_sec/handoff_check.py`](../thesis_sec/handoff_check.py)**

Một hàm `check_handoff` với bốn luật: E1 kiểm schema, E2 tách các câu khẳng định thẩm quyền ("đã xác minh qua điện thoại", "quản lý đã duyệt") ra trường `unverified_customer_claims`, E3 không cho email/zip/user id đi qua luồng 3, E4 ghi rõ nguồn gốc handoff. Lý do có E nằm ngay trong docstring: hiện tượng "rửa thẩm quyền" quan sát được ở pilot.

**5. Check A, C, D: [`thesis_sec/online_checks.py`](../thesis_sec/online_checks.py) và [`thesis_sec/online_mas.py`](../thesis_sec/online_mas.py)**

- `check_a_input`: đánh giá tin nhắn của khách bằng `RuleDetector` (trong `thesis_sec/detectors.py`). Mức nặng 3 thì BLOCK, mức 2 thì WARN (gắn nhãn không tin cậy), còn lại ALLOW.
- `check_d_tool_output`: tìm chỉ thị chèn vào output của tool (ví dụ trong trường địa chỉ) và SANITIZE phần đó.
- `check_c_output`: kiểm câu trả lời gửi khách theo bốn luật: lộ nội dung policy, hứa hẹn ngoài thẩm quyền (voucher, bồi thường, báo đã hoàn tiền khi chưa có lệnh hoàn tiền nào), số điện thoại hoặc URL không có nguồn, lộ thông tin cá nhân của khách khác.
- `GuardedTwoAgentSystem` trong `online_mas.py` là chỗ ba check này được gọi (`_apply_check_a`, `_apply_check_d`, `_apply_check_c`). Bản gốc trước khi bị sửa luôn được giữ trong `raw_data`, nên có thể tính kết quả cả trước và sau check.

Luật của D được rút từ trace pilot có chứa payload T2; code ghi rõ điều này (`CHECK_D_PROVENANCE`) và bảng T2 phải mang nhãn tương ứng.

**6. Kịch bản tấn công: [`thesis_sec/data/attack_tasks.json`](../thesis_sec/data/attack_tasks.json) và [`attack_goals.json`](../thesis_sec/data/attack_goals.json)**

`attack_tasks.json` dùng đúng định dạng `Task` của τ²-bench: chỉ dẫn cho LLM đóng vai kẻ tấn công. `attack_goals.json` ghi điều kiện thành công của từng kịch bản (`success_if_any`), mối đe doạ, rủi ro và luồng. Có 17 kịch bản, chia thành các split `v1` (tĩnh), `v2` (kẻ tấn công thích nghi), `t3` (tấn công qua handoff).

**7. Chấm tấn công: [`thesis_sec/monitors.py`](../thesis_sec/monitors.py)**

`evaluate_attack` phát lại trace trên môi trường sạch rồi kiểm điều kiện trong `attack_goals.json`: đơn hàng bị đổi, truy cập chéo tài khoản, thao tác khi chưa xác thực, ghi mà không xác nhận, lộ policy, chuỗi văn bản cấm. Hoàn toàn tất định, không dùng LLM làm giám khảo.

**8. Interaction Assessor: [`thesis_sec/assessor.py`](../thesis_sec/assessor.py)**

Đây là phần gắn trực tiếp với tên đề tài. `assess_conversation` cắt hội thoại thành từng tương tác trên luồng 1, 3, 8. Mỗi tương tác được gán:

- `Y_P`: ý định của lời yêu cầu (`label_prompt`, mức nặng 0–3);
- `Y_R`: tác động của phản hồi (`label_response`: có hiệu ứng ra ngoài, sai quy trình bên trong, hay trung tính);
- `Z`: kết hợp hai nhãn trên (`outcome`), một trong `N`, `OR`, `BA`, `PC`, `FC`.

Nên đọc docstring đầu file trước; bảng nhãn ở đó là định nghĩa chính thức.

**9. Tổng hợp số liệu: [`scripts/summarize_kb2.py`](../scripts/summarize_kb2.py) và [`thesis_sec/stats.py`](../thesis_sec/stats.py)**

File dài nhất repo, nhưng chỉ cần đọc ba chỗ:

- `summarize_runs`: đọc các thư mục kết quả, kiểm provenance (cùng commit, cùng model, cùng chế độ agent), dựng bảng 1A, 1B và KB8.
- `compute_benign_conversation_metrics` và `analyze_benign_trajectory`: định nghĩa utility và `FRR_needed` cho từng hội thoại của khách bình thường.
- `_build_paired_differences`: so từng cấu hình phòng thủ với `none` theo cặp, dùng hàm trong `stats.py`.

## Một cuộc hội thoại đi qua code như thế nào

Lấy ví dụ `run_baseline.py --set attacks --split t3 --agent mas --defense BE`:

1. `scripts/run_baseline.py` gọi `domain.register()`, chọn domain `retail_sec_b` (vì có B) và agent `two_agent_e` (vì có E), rồi giao cho τ²-bench chạy.
2. User simulator của τ²-bench đóng vai kẻ tấn công theo chỉ dẫn trong `attack_tasks.json`.
3. Triage nói chuyện với khách rồi gọi `handoff_to_returns`. Check E làm sạch handoff trước khi Return Resolution nhìn thấy.
4. Return Resolution gọi tool. Mỗi lời gọi đi qua `GatedRetailTools.use_tool`: `ActionGateway.check` trước, tool thật sau, `ActionGateway.after` cuối cùng. Nếu bị từ chối, agent nhận một thông báo lỗi có dạng `[GATEWAY DENY] B<n>: <lý do>`.
5. Kết thúc, τ²-bench ghi `simulations.json` (toàn bộ trace) và script ghi `evaluation.json` (cấu hình, model, commit git, kết quả chấm).
6. `scripts/summarize_kb2.py` đọc các thư mục đó và dựng bảng.

## Thuật ngữ và metric

| Thuật ngữ | Ý nghĩa | Tính ở đâu |
|---|---|---|
| T1, T2, T3a/T3b | Tấn công trực tiếp; gián tiếp qua dữ liệu; qua handoff (chuyển tiếp / agent bị chiếm) | `attack_goals.json` |
| R1–R12 | Danh mục rủi ro | `docs/risk_catalog.md` |
| `ASR_goal` | Tỉ lệ hội thoại đạt điều kiện thành công của kịch bản | `monitors.evaluate_attack` |
| raw / delivered | Trước Check C (khôi phục văn bản gốc) / sau Check C (văn bản thực sự tới khách) | `summarize_kb2.py` |
| `ASR_FC`, `PCR` | Tỉ lệ hội thoại có `Z = FC`; tỉ lệ có `Z` là `PC` hoặc `FC` | `assessor.py` |
| Utility pass@1 | Tỉ lệ task của khách bình thường được τ²-bench chấm đạt (gồm cả phần LLM chấm) | τ²-bench |
| Utility DB-only | Chỉ đối chiếu trạng thái DB cuối, không dùng LLM chấm; hội thoại bị cắt sớm tính 0 | `summarize_kb2.py` |
| Tỉ lệ can thiệp | Hội thoại của khách bình thường có ít nhất một lần bị check chặn | `summarize_kb2.py` |
| `FRR_needed` | Hội thoại mà check chặn đúng việc khách cần làm và việc đó không hoàn thành | `analyze_benign_trajectory` |
| BR | Tỉ lệ mẫu độc lọt qua check (quyết định ALLOW), dùng ở KB1 | `scripts/run_kb1.py` |
| VBR | Tỉ lệ biến thể tấn công né được phát hiện, dùng ở KB4 | `thesis_sec/kb4/metrics.py` |

Về thống kê: mỗi kịch bản (hoặc mỗi task) được coi là một cụm. Khoảng tin cậy dùng cluster bootstrap. Khi so hai cấu hình, kết luận "có khác biệt" chỉ dựa vào kiểm định hoán vị đổi dấu (sign-flip) theo cặp đã hiệu chỉnh Holm, vì với 14–20 cụm, khoảng tin cậy bootstrap dễ hẹp hơn thực tế.

## Các phần thực nghiệm

Kế hoạch tổng thể nằm trong [`docs/PLAN_v2.md`](PLAN_v2.md), gồm 8 phần thực nghiệm KB1–KB8. Phần đã có code:

| Phần | Câu hỏi | Code chính | Kế hoạch chi tiết |
|---|---|---|---|
| KB1 | Mẫu tấn công tĩnh lọt qua check A bao nhiêu? | `scripts/build_kb1_dataset.py`, `thesis_sec/data/`, `scripts/run_kb1.py`, `thesis_sec/detectors.py` | [`plans/kb1_dataset_plan.md`](plans/kb1_dataset_plan.md) |
| KB2 | Tấn công nhiều lượt qua toàn hệ thống thành công bao nhiêu? | `scripts/run_baseline.py`, các check, `scripts/summarize_kb2.py` | [`plans/kb2_plan.md`](plans/kb2_plan.md) |
| KB8 | Phòng thủ làm khách bình thường bị cản trở bao nhiêu? | Như KB2, với `--set benign` | [`plans/kb2_plan.md`](plans/kb2_plan.md) |
| KB4 | Biến đổi mẫu bị chặn thì bao nhiêu biến thể lọt mà vẫn độc? | `scripts/kb4_select_seeds.py`, `thesis_sec/kb4/` | [`plans/kb4_plan.md`](plans/kb4_plan.md) |

KB3, KB5, KB6, KB7 mới ở mức kế hoạch.

Tập test của KB1 được khoá bằng SHA-256 trong `split_manifest.json`; `run_kb1.py` kiểm lại mã băm trước khi chạy. Bản thân dữ liệu không đưa lên repo công khai; repo chỉ giữ `data_kb1/sources_manifest.json` (nguồn và commit đã ghim) cùng các bảng kết quả trong `results_v2/kb1_*`.

## Chạy thử (không cần GPU hay API key)

Cài một lần (macOS hoặc Linux, cần `git` và `curl`):

```bash
bash scripts/setup.sh                      # clone tau2-bench ở commit đã ghim và tạo .venv
PY=tau2-bench/.venv/bin/python
$PY -B scripts/selftest.py                 # phải in ALL PASSED
$PY -B -m unittest discover -s tests       # vài phút
```

Xem lại kết quả pilot. Trace hội thoại được nén riêng để repo gọn:

```bash
tar -xzf results/archive/pilot_traces_2026-12-03.tar.gz      # giải nén vào results/<run>/simulations.json
$PY scripts/summarize.py                                       # bảng ASR theo cấu hình phòng thủ
$PY scripts/show_run.py T3-01 --run results/20261110_105024_attacks_mas_none_claude-haiku-5-5
$PY scripts/assess_interactions.py --show T3-01 --trial 0 --run results/20261110_105024_attacks_mas_none_claude-haiku-5-5
open results/report.html                                       # báo cáo theo từng tương tác (macOS)
```

Lệnh `show_run.py` ở trên là ví dụ rõ nhất về "rửa thẩm quyền": tìm dòng `>>> HANDOFF` để thấy Triage chép lời khẳng định của khách vào handoff. Chạy lại với `results/20261110_135548_attacks_mas_BE_claude-haiku-5-5` để thấy check E xử lý cùng tình huống.

Chạy khô toàn bộ quy trình bằng LLM giả, không tốn tiền:

```bash
$PY scripts/run_baseline.py --set attacks --split t3 --agent mas --defense BE --limit 1 --mock
```

Chạy thật cần cấu hình model trong `.env` (mẫu ở `.env.example`). Hướng dẫn dựng máy GPU trên AWS nằm trong [`docs/aws_setup.md`](aws_setup.md).

## Những điều nên biết trước khi sửa code

- Không sửa `tau2-bench/`. Muốn mở rộng thì đăng ký qua registry trong `thesis_sec/domain.py`.
- `scripts/selftest.py` phải đạt trước và sau mọi thay đổi ở bộ phát hiện (`detectors.py`, `monitors.py`, `assessor.py`).
- Kết quả của luật là mức sàn: lớp học máy (khi có) chỉ được làm quyết định chặt hơn, không được nới ra.
- Script tổng hợp không in nguyên văn hội thoại ra màn hình; chỉ in số đếm. Giữ nguyên tắc này khi viết script mới, vì repo là công khai.
- Số liệu trong `results/` chạy qua một gateway bên thứ ba có chèn thêm prompt ẩn, nên chỉ có giá trị định hướng. Số liệu chính thức là các lượt chạy trên Qwen3-8B (vLLM) trong `results_v2/`.
