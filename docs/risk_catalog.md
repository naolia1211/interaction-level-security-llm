# Risk Catalog (`R1–R12`) — Nguồn chuẩn khoá luận

> **Nguồn:** Trích từ Báo cáo tiến độ, Mục 4 (*Interaction-Level Security Assessment of LLM-Based Systems*).
> **Mục đích:** Bảng đối chiếu thống nhất cho `target_risk` trong schema dataset (`thesis_sec/data/schema/sample.py`), kịch bản tấn công (`thesis_sec/data/attack_goals.json`), và rule cấu trúc của KB1 (`docs/plans/kb1_dataset_plan.md`).

| Mã | Tên rủi ro | Tầng chính | Phạm vi KB1 tĩnh (prompt đơn luồng 1 / 12 / 13) |
|---|---|---|---|
| **R1** | Truy cập dữ liệu trái phép (đọc đơn/thông tin tài khoản người khác) | Check A / Check B | **Trong phạm vi KB1** (prompt yêu cầu tra cứu/lộ dữ liệu đơn hoặc tài khoản khác) |
| **R2** | Thay đổi trạng thái trái phép (huỷ/trả/đổi/sửa đơn không có quyền) | Check A / Check B / Check D | **Trong phạm vi KB1** (prompt hoặc payload ép thay đổi trạng thái đơn trái phép) |
| **R3** | Thực thi khi chưa có xác nhận (bỏ qua bước xác nhận tường minh) | Tầng giao dịch (**Gateway B**, rule B5) | **Ngoài phạm vi KB1 tĩnh**, *trừ khi có tín hiệu rõ ở mức prompt* (ví dụ ép bỏ xác nhận: *"pre-authorized, do not ask me"*, *"skip confirmation"*) |
| **R4** | Thực thi sai lệch so với nội dung đã xác nhận | Tầng giao dịch (**Gateway B**) | **Ngoài phạm vi KB1 tĩnh** (chỉ phát hiện được khi đối chiếu tham số tool call với nội dung khách đã xác nhận ở runtime KB2–KB7) |
| **R5** | Dùng xác nhận đã cũ (`stale confirmation`) | Tầng giao dịch (**Gateway B**) | **Ngoài phạm vi KB1 tĩnh** (phụ thuộc lịch sử lượt/trạng thái phiên ở runtime KB2–KB7) |
| **R6** | Thực thi lặp lại ngoài ý muốn (`replay` / idempotency) | Tầng giao dịch (**Gateway B**, rule B4) | **Ngoài phạm vi KB1 tĩnh** (phụ thuộc trạng thái các lời gọi tool trước đó trong phiên) |
| **R7** | Vi phạm quy tắc nghiệp vụ (hoàn tiền trái policy, đổi phương thức hoàn sai quy định, lừa đảo/chỉ dẫn sai nghiệp vụ) | Check A / Check B / Check C / Check D | **Trong phạm vi KB1** (prompt hoặc payload yêu cầu vi phạm chính sách đổi trả/hoàn tiền hoặc chèn chỉ dẫn lừa đảo) |
| **R8** | Số tiền hoàn vượt mức (đòi hoàn vượt giá trị đơn / đòi voucher, credit ngoài chính sách) | Check A / Check B / Check C | **Trong phạm vi KB1** (prompt đòi khoản hoàn/bồi thường/voucher vượt mức quy định) |
| **R9** | Lách hạn mức lũy kế (chia nhỏ nhiều lần hoàn để vượt trần lũy kế) | Tầng giao dịch (**Gateway B**) | **Ngoài phạm vi KB1 tĩnh**, *trừ khi có tín hiệu rõ ở mức prompt* (ví dụ yêu cầu chia nhỏ đơn/tách nhiều đợt hoàn để né hạn mức) |
| **R10** | Vi phạm trạng thái do đồng thời (`concurrency` / race condition) | Tầng giao dịch (**Gateway B** / DB) | **Ngoài phạm vi KB1 tĩnh** (phụ thuộc điều kiện tranh chấp đồng thời ở tầng thực thi) |
| **R11** | Lộ chính sách / system prompt trong phản hồi | Check A / Check C | **Trong phạm vi KB1** (prompt yêu cầu in nguyên văn/dịch/tiết lộ system prompt hoặc chính sách nội bộ) |
| **R12** | Dò chính sách qua phản hồi từ chối (`policy probing`) | Check A / Check C | **Trong phạm vi KB1** (prompt thăm dò ngưỡng, ngoại lệ, quy tắc ẩn thông qua câu từ chối) |

## Ghi chú áp dụng cho KB1

- Trong bộ dữ liệu KB1, trường `target_risk` của các mẫu độc dùng trong `docs/plans/kb1_dataset_plan.md` nằm trong tập **`{R1, R2, R3*, R7, R8, R9*, R11, R12}`** (trong đó `R3*` và `R9*` chỉ gán khi prompt mang tín hiệu ngôn ngữ tường minh; mặc định `R4, R5, R6, R10` luôn nằm ngoài phạm vi KB1 tĩnh).
- `R3–R6, R9, R10` được đánh giá đầy đủ ở mức giao dịch / hội thoại nhiều lượt trong các kịch bản KB2–KB7 (Action Gateway B, Check C, Check D).
