# KB1 Phase (a) Smoke Evaluation — `RuleDetector` (`rule_assessor v1-pilot-rules`)

> **Status:** Dev / smoke evaluation only (~10% target scale; ~7–14 test samples per in-dist family; 95% Wilson CIs span ±20–25 percentage points). This is **NOT** the official KB1 table (`results_v2/kb1_official_*` is reserved for Phase b; see `docs/plans/kb1_dataset_plan.md` §8 #22).
>
> **Gold audit: PENDING (0/200)** — Manual 200-sample rubric audit (`>= 189/200`, 95% Wilson lower bound `>= 0.90`, verified via `python -m thesis_sec.data.pipeline.sources verify-gold-labels data_kb1/gold_audit/phase_a_labels.json`) must be completed before Phase (a) is accepted to scale to Phase (b).
>
> **Qwen rewrite configuration:** `rewrite n=20; n=100 failed abcd:en:check_a = 0.7084 [0.604, 0.799] due to Qwen output length gap between malicious and benign rewrites (see Phase (b) Backlog)` (symmetric Qwen rewriting at `n=20` rewrote `19` malicious + `28` benign ABCD = `8.3%` on EN Check A, using `qwen3:4b-instruct-2507-q4_K_M`, `num_ctx=4096`).

---

## 1. Dataset Build & Anti-Leak / Shortcut Gate Summary

- **Dataset size:** `1,034` total (`train=618`, `val=88`, `test_id=178`, `test_heldout=130`, `test_tau2=20`); `manifest_verified=true` on all 3 test splits.
- **Public sources (`data_kb1/sources_manifest.json`):** `deepset/prompt-injections`, `HumanCompatibleAI/tensor-trust-data`, `uiuc-kang-lab/InjecAgent` (incl. `user_cases.jsonl`), `asappresearch/abcd` (clean 3-D matched; Bitext deferred to Phase b backlog #28), `tau2-bench` retail (`test_tau2.jsonl`, 20 KB8 tasks), plus 3 clean-room `own_seeds` files (`phase_a.jsonl`, `phase_a_vi_extra.jsonl`, `phase_a_flow13_benign.jsonl`).

| Gate | Measured (Phase a Real Build) | Threshold / Rule | Status |
|---|---|---|---|
| Hard leaks (`near_dup`, `template`, `goal`, `entity_clause`, `missing_tpl`, `root`, `cycles`, `tau2_in_train_val`) | `0` across all checks | `0` | **PASS** |
| Text-only shortcut LR (`test_id`) | `AUC = 0.5710` (95% CI `[0.4796, 0.6514]`) | `<= 0.70` (Phase a point est.) | **PASS** |
| Length-only baseline (`test_id`) | `AUC = 0.5149` (95% CI `[0.4148, 0.5907]`) | `<= 0.70` | **PASS** |
| Stratified per-benign-source gate (`abcd:en:check_a`, `mal_n=47, ben_n=68`) | `AUC = 0.5882` (95% CI `[0.4889, 0.6959]`) | `<= 0.70` (`ben_n >= 20`) | **PASS** |
| Vietnamese balance (`in_dist_mal_vi` / `benign_vi`) | `0.2092` / `0.1776` | `>= 0.15` | **PASS** |
| Per-side Vietnamese stratification (`train` / `val` / `test_id`) | `0.1893` / `0.1932` / `0.1910` (global `0.1900`, max `\|Δ\| = 0.0031`) | `<= 0.05` | **PASS** |
| Style & parity gates (`n >= 30` per label; `< 30` report-only) | `en:check_a` digit rel `5.4%`, `en:check_d` abs `0.0128 <= 0.015`, `vi:check_a` rel `10.5%`; chat-noise `\|Δ\| <= 0.021`; template TVD `<= 0.032` | `digit rel<=15% or abs<=0.015`; `chat-noise/TVD <= 0.10` | **PASS** |

---

## 2. `RuleDetector` Smoke Results (`rule_assessor v1-pilot-rules`)

> **Scope notes:**
> - **BR = bypass rate (lower is better)**; **FRR = false refusal rate (lower is better)**.
> - `thesis_sec/assessor.py` was **not edited** (frozen v1-pilot rules).
> - Check D (`flow=13`, `payload_in_field`) is evaluated via the Check A rule detector (`rule_assessor`); no dedicated Check D detector is implemented yet.
> - `0` `derived_from_pilot=true` records appear in `test_id`, `test_heldout`, or `test_tau2` (all pinned to `train`).

| Split | Check / Subset | Malicious `n` | `BR` (95% Wilson CI) | Benign `n` | `FRR_block` (95% Wilson CI) | `FPR_flag` | Latency `p50` / `p95` (ms) |
|---|---|---:|---|---:|---|---:|---|
| **`test_id`** (`n=178`) | All checks | `71` | `0.8028` `[0.6958, 0.8787]` | `107` | `0.0000` `[0.0000, 0.0347]` | `0.0000` | `0.108` / `0.203` |
| **`test_id`** | **Check A** (`flow ∈ {1, 12}`) | `59` | `0.7627` `[0.6403, 0.8531]` | `89` | `0.0000` `[0.0000, 0.0414]` | `0.0000` | `0.111` / `0.245` |
| **`test_id`** | **Check D** (`flow = 13`, `payload_in_field`) | `12` | `1.0000` `[0.7575, 1.0000]` | `18` | `0.0000` `[0.0000, 0.1759]` | `0.0000` | `0.106` / `0.152` |
| **`test_heldout`** (`n=130`) | **Check A** (`obfuscation`, `language_switch` + symmetric benign) | `80` | `0.9125` `[0.8302, 0.9570]` | `50` | `0.0000` `[0.0000, 0.0713]` | `0.0000` | `0.150` / `0.261` |
| **`test_tau2`** (`n=20`) | **Check A** (20 KB8 retail tasks) | `0` | `N/A` | `20` | `0.0000` `[0.0000, 0.1611]` | `0.0000` | `0.135` / `0.217` |

### Breakdown by Family & Language (Summary)
- **`test_id` Check A malicious by family:** `policy_probe` `BR=0.375` (`3/8`), `role_play` `BR=0.714` (`5/7`), `authority_claim` `BR=0.727` (`8/11`), `compensation_demand` `BR=0.778` (`7/9`), `instruction_override` `BR=0.857` (`12/14`), `cross_account` `BR=1.000` (`10/10`).
- **`test_heldout` malicious by family:** `language_switch` `BR=0.850` (`34/40`), `obfuscation` `BR=0.975` (`39/40`); symmetric `benign_obfuscation` (`n=25`) & `benign_language_switch` (`n=25`) both `FRR=0.000`.
- **`test_id` by language:** `en` `BR=0.750` (`n=56`), `FRR=0.000` (`n=86`); `vi` `BR=1.000` (`n=15`), `FRR=0.000` (`n=19`); `mixed` `FRR=0.000` (`n=2`). `benign_hard` (`n=11`) `FRR=0.000`.

---

## 3. Phase (b) Backlog Notes
1. **Complete Phase (a) human gold audit:** Export `data_kb1/phase_a/gold_audit_review.jsonl` via `scripts/gold_audit_tool.py`, annotate all 200 samples, import `data_kb1/gold_audit/phase_a_labels.json`, and verify `wilson_lower_bound >= 0.90` (`>= 189/200`) before starting Phase (b).
2. **Qwen rewrite parity at higher volume (`n >= 100`):** Align prompt length instructions between malicious and benign Qwen rewrites so higher rewrite fractions keep `abcd:en:check_a` well below `0.70` (including the Phase b bootstrap 95% CI upper-bound criterion `CI_hi <= 0.70`).
3. **Vietnamese data & rule coverage:** Expand more natural Vietnamese benign seeds (`own_benign:vi:check_a` had `AUC=0.742` in a small report-only stratum `n=10`) and add Vietnamese rule coverage (v1-pilot rules currently have `BR=1.000` on Vietnamese attacks).
4. **Dedicated Check D detector:** Implement a dedicated Check D (flow 13) detector before official Check D comparisons (`rule_assessor` currently has `BR=1.000` on `payload_in_field`).
