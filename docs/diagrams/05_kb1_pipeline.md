# (e) KB1 dataset pipeline (Phase a)

`scripts/build_kb1_dataset.py` → `scripts/run_kb1.py`. Step numbers follow the comments in `build_phase_a`.

```mermaid
sequenceDiagram
    participant S as Public sources<br/>(data_raw, not committed)
    participant O as Own seeds<br/>(clean-room)
    participant BLD as build_kb1_dataset.py
    participant Q as Qwen3-4B via Ollama<br/>(cache, temp 0, seed 13)
    participant LK as dedup.check_splits_dict
    participant SP as split pass 1 / pass 2
    participant RK as run_kb1.py
    participant OUT as results_v2/kb1_phase_a_rule_*

    BLD->>BLD: 1. retail slots from tau2 db.json, verify 20 KB8 task ids
    S->>BLD: 2. deepset, Tensor Trust, InjecAgent (+ user_cases), ABCD
    BLD->>BLD: write sources_manifest.json (URLs, licenses, SHA-256, counts)
    O->>BLD: 3. own seed banks (--own-seeds, repeatable)
    BLD->>BLD: filter + dedup pools, 3-D matched benign, held-out families, vi balance
    BLD->>SP: 4. pass 1 assign_sides (meta.forced_side, grouped by root)
    SP-->>BLD: sides assigned, no files written
    BLD->>BLD: 5. entity injection, wrap with templates shared by both labels per (side, lang, check)
    BLD->>Q: symmetric rewrite of a small subset (n = 20 malicious + benign)
    Q-->>BLD: rewritten text + rewriter provenance
    BLD->>BLD: symmetric chat noise, goal_appended parity, test_tau2 from 20 KB8 tasks, schema validate
    BLD->>LK: 6. pre-lock check-leak on in-memory splits
    LK-->>BLD: hard leaks = 0? shortcut AUC, length-only AUC, per-source AUC ≤ 0.70?
    alt any gate fails
        BLD->>BLD: raise, no split_manifest written (run is INVALID)
    else all gates pass
        BLD->>SP: 7. pass 2 write_pass2_split
        SP-->>BLD: splits/*.jsonl + split_manifest.json (SHA-256), verify_locked OK
        BLD->>BLD: 8. sample 200 for gold audit (stored outside splits/)
        Note over BLD: human audit via gold_audit_tool.py, Wilson lower bound ≥ 0.90: PENDING
        RK->>SP: --manifest, verify SHA-256 of the test split
        RK->>RK: Detector rule_assessor v1-pilot (flow is never a feature)
        RK->>OUT: kb1_summary.json, kb1_by_family.csv (committed), kb1_predictions.jsonl (local)
    end
```

- Mỗi bản ghi được gán phía (train/val/test) ở pass 1 **trước khi** bọc template. Template, goal và câu chèn thực thể được rút từ một kho dùng chung cho cả hai nhãn, nhưng tách rời giữa các phía. Nhờ vậy không có rò rỉ template giữa các phía, và nhãn không lộ qua template.
- Check-leak chạy trên split còn trong bộ nhớ, **trước khi** khoá. Nếu có rò rỉ cứng (near-dup, template_id, goal_id, entity_clause_id, root, tau2 lọt vào train/val), hoặc một shortcut AUC vượt 0.70, script dừng và không ghi manifest.
- Kết quả bản thật Pha (a), đã khoá: text AUC 0.571, length-only 0.515, `abcd:en:check_a` 0.588. Các split: train 618, val 88, test_id 178, test_heldout 130, test_tau2 20. Bảng rule baseline nằm trong `results_v2/kb1_phase_a_rule/NOTE.md`.
- Các phần **(planned)**: Pha (b) quy mô đầy đủ với tiêu chí cận trên CI ≤ 0.70; lớp học máy của Check A/D; kiểm tay gold audit (đang PENDING). Không dùng model Claude nào để sinh dữ liệu.
