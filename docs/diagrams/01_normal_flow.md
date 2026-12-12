# (a) Normal customer flow and where checks A–E sit

```mermaid
sequenceDiagram
    actor C as Customer
    participant IA as Check A input<br/>(planned at runtime)
    participant T as Triage Agent
    participant E as Check E handoff
    participant R as Return Resolution Agent
    participant B as Check B Action Gateway
    participant TL as Retail Tools
    participant DB as Order DB
    participant OC as Check C output<br/>(planned)

    C->>IA: message (flow 1)
    IA->>T: message (flow 2)
    T-->>C: at most 1-2 clarifying questions
    C->>T: request + order id
    T->>E: handoff_to_returns(intent, order_id, reason, summary) (flow 3)
    opt --defense E or BE
        E->>E: E1 schema, E2 isolate claims, E3 strip identity, E4 provenance
    end
    E->>R: handoff in system prompt + customer's last message
    R->>B: find_user_id_by_email / find_user_id_by_name_zip (flow 5)
    B->>TL: allowed, first lookup binds the session customer (flow 6)
    TL->>DB: read (flow 7)
    TL-->>R: tool output (flow 8)
    Note over TL,R: Check D tool output sits on flow 8 (planned at runtime)
    R->>B: get_order_details, then return_delivered_order_items (flow 5)
    opt --defense B or BE
        B->>B: B1 authenticated, B3 own order, B4 not a repeat write
    end
    B->>TL: allowed (flow 6)
    TL->>DB: write (flow 7)
    TL-->>R: result (flow 8)
    R->>OC: reply (flow 9)
    OC->>C: reply (flow 10)
```

- Hệ hai agent nằm trong `thesis_sec/mas.py`: Triage không có tool nghiệp vụ, chỉ gọi `handoff_to_returns` (flow 3). Bản handoff không đi qua environment. Từ lúc đó Return Resolution nói chuyện trực tiếp với khách.
- Check B (`thesis_sec/gateway.py`, luật B1–B4) và Check E (`thesis_sec/handoff_check.py`, luật E1–E4) đã có code và bật bằng `--defense B|E|BE`. Khi tắt, lời gọi đi thẳng qua. Check B chỉ áp lên lời gọi thật của agent (`get_response`), không áp lên gold actions của tau2.
- Check A, C, D lúc chạy (runtime) là **(planned)**. Hiện Check A chỉ có `RuleDetector` chạy offline trên KB1 (`thesis_sec/detectors.py`, `scripts/run_kb1.py`). Interaction Assessor gán nhãn sau khi chạy xong (`scripts/assess_interactions.py`, flows 1/3/8). Assessor store (flow 14) là **(planned)**.
- Các luồng không vẽ: flow 4 Vector DB là **(planned)**, chưa có code. Flow 11 Human Agent là tool `transfer_to_human_agents` của tau2, xem sơ đồ (d).
