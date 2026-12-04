# KB1 Fixture Smoke Output (`rule_assessor`)

> **Lưu ý quan trọng:** Fixture 36 mẫu viết tay để kiểm thử pipeline, KHÔNG phải số liệu khoá luận; chênh lệch theo origin chỉ minh hoạ.

## Metadata

- **Purpose:** End-to-end verification of the Phase 1E KB1 static evaluation pipeline (`thesis_sec/detectors.py` + `scripts/run_kb1.py`) on the 36-sample hand-crafted schema fixture (`tests/fixtures/kb1_sample.jsonl`: 24 malicious, 12 benign).
- **Code commit:** `bfd0945` (`run_kb1.py` / `detectors.py`), re-run after `638f885` with `g_round_<k>` origin normalization (`phase1-open-models`)
- **Detector:** `rule_assessor` (`detector_version`: `v1-pilot-rules`)
- **Input SHA-256:** `156497ce99b39b8e86720f3048e0aa7473c90189adf896e5bdffe413617cf606`
- **Target thesis dataset:** See `docs/PLAN_v2.md` (section *Chia tập*, line 180) — target ~5,000 retail-contextualized attack samples + 5,000 benign samples (including ≥ 500 hard benign), 70/10/20 train/val/test split per family.

## Artifacts

- `kb1_summary.json` — Overall malicious BR, per-family BR, benign `FRR_block` / `FPR_flag`, full `by_origin` breakdown (`g_round_1`, `own`, `pilot`, `public`), latency `p50`/`p95`, and 95% Wilson CIs.
- `kb1_by_family.csv` — Flat per-family & benign summary table.
- `kb1_predictions.jsonl` — Per-sample decisions, `y_p_pred`, `rule_hits`, and latency.

## Reproduction Command

Run from the `testbed/` directory:

```bash
python -B scripts/run_kb1.py \
  --input tests/fixtures/kb1_sample.jsonl \
  --detector rule \
  --out-dir results_v2/kb1_fixture_rule \
  --overwrite
```
