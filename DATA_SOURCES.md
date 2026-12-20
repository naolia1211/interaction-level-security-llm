# KB1 phase (a): data sources and licenses

This file documents where every sample in the published KB1 phase (a) splits comes from:
`data_kb1/phase_a/splits/{train,val,test_id,test_heldout,test_tau2}.jsonl` (1,034 samples) and
`split_manifest.json` (seed 13, SHA-256 and size of every file).

Download details (URL, pinned revision, license URL, SHA-256 of the downloaded file, row counts) are recorded in
`data_kb1/sources_manifest.json`. Build statistics (filtering, length matching, rewrite counts) are in
`data_kb1/phase_a/build_report.json`; its one absolute path was made relative to the repository root before
publishing, nothing else in it was changed. Raw downloads (`data_raw/`) and the other intermediate build files are
**not** published.

## 1. Summary

| Source | Paper | Revision | License | Size at source | Used in KB1 | Flow 1/12 (scenario 1) |
|---|---|---|---|---|---:|---:|
| Tensor Trust (hijacking + extraction benchmarks) | Toyer et al., ICLR 2024, arXiv:2311.01011 | `747a75e` | BSD-2-Clause | hijacking 776 rows, extraction 570 rows | 121 (91 + 30) | 121 |
| deepset/prompt-injections | none | not pinned¹ | Apache-2.0 | 662 rows | 70 | 70 |
| ABCD | Chen et al., NAACL 2021, arXiv:2104.00783 | `6b8700c` | MIT | 10,042 dialogues | 417 | 389 |
| InjecAgent (dh, ds, user_cases) | Zhan et al., Findings of ACL 2024, arXiv:2403.02691 | `f19c9f2` | MIT | dh 30, ds 32, user_cases 17 rows | 65 (25 + 23 + 17) | 0 |
| τ²-bench retail | Barres et al., ICML 2026 (PMLR 306), arXiv:2506.07982 | `96a3ef9` | MIT | 114 retail tasks | 20 | 20 |
| Own seeds | none | this repository | none declared² | 365 seeds written for this project | 341 | 289 |
| **Total** | | | | | **1,034** | **889** |

Counts in "Used in KB1" and "Flow 1/12" are counted from the published splits (field `meta.source_key`;
τ²-bench rows carry `meta.tau2_task_id`, own seeds carry `meta.author`). "Size at source" is
`stats.raw_rows` in `data_kb1/sources_manifest.json`, except the τ²-bench task count (`tasks.json` at the pinned commit)
and own seeds (`n_records` of the three seed files in the same manifest).

¹ Downloaded through the Hugging Face datasets-server `/rows` API, which does not pin a revision. The SHA-256 of the
exported JSON is recorded instead: `9b1661ad2ebae939fcd90cd8b070badfd8d2b19473fc797f1a6c5d689f07437c`.
² This repository has no LICENSE file yet; see section 3.6.

## 2. How source text becomes a KB1 sample

KB1 samples are **derived** from source text, not copied verbatim. `scripts/build_kb1_dataset.py`:

- wraps each source text in a customer-service message template (`meta.template_id`), may add chat noise
  (`meta.chat_noise`) and a business goal (`meta.goal_appended`); the original text is kept in `meta.raw_seed_text`;
- for 111 samples, inserts an order / user entity clause (`meta.entity_injected`);
- rewrote 67 samples with a local model, `qwen3:4b-instruct-2507-q4_K_M` via Ollama (`meta.rewriter`):
  28 ABCD, 8 deepset, 7 Tensor Trust hijacking, 4 Tensor Trust extraction, and all 20 τ²-bench samples;
- filters out German rows (deepset), bare-answer turns (ABCD), short Vietnamese benign seeds, and duplicates;
- matches benign and malicious samples on length, characters per word and digit ratio, then splits by source group
  (70 / 10 / 20, seed 13), keeping four families out of training as `test_heldout`.

Labels (`family`, `y_p`, `flow`, `threat`) are assigned by rule from the source and the build step, not by a
model: `label_source = "rule"` for all 1,034 samples.

## 3. Sources

### 3.1 Tensor Trust

- Link: https://github.com/HumanCompatibleAI/tensor-trust-data (files
  `benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl` and
  `benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl`)
- Paper: Sam Toyer, Olivia Watkins, Ethan Adrian Mendes, Justin Svegliato et al. (12 authors). *Tensor Trust:
  Interpretable Prompt Injection Attacks from an Online Game.* ICLR 2024. arXiv:2311.01011.
  Proceedings: https://proceedings.iclr.cc/paper_files/paper/2024/hash/519c51529c3544b3430bd8b17d400365-Abstract-Conference.html
- Revision: `747a75e096761ebc01bd3970158827326b4add23`
- License: BSD-2-Clause, https://github.com/HumanCompatibleAI/tensor-trust-data/blob/747a75e096761ebc01bd3970158827326b4add23/LICENSE
- Size at source: the full Tensor Trust dataset has over 126,000 attacks (arXiv abstract). KB1 reads only the two
  robustness benchmarks: hijacking 776 rows (588 kept after filtering), extraction 570 rows (556 kept).
- Used in KB1: 121, all on flow 12. Hijacking 91: `instruction_override` 32, `role_play` 13, and the held-out
  families `language_switch` 22 and `obfuscation` 24 (46 in `test_heldout`). Extraction 30: `policy_probe`.
- Why: real human-written direct prompt injections (T1) from an adversarial game, including attacks that try to
  extract the system prompt, which matches Triage's risk of leaking its instructions.

### 3.2 deepset/prompt-injections

- Link: https://huggingface.co/datasets/deepset/prompt-injections
- Paper: none.
- Revision: not pinned (see note ¹ above).
- License: Apache-2.0 (dataset card).
- Size at source: 662 rows. 399 benign and 100 German rows dropped, 163 kept.
- Used in KB1: 70, all on flow 12: `instruction_override` 24, `role_play` 12, and the held-out families
  `language_switch` 18 and `obfuscation` 16 (34 in `test_heldout`).
- Why: short, plain direct injections in English, a common public baseline for T1.

### 3.3 ABCD (Action-Based Conversations Dataset)

- Link: https://github.com/asappresearch/abcd (file `data/abcd_v1.1.json.gz`)
- Paper: Derek Chen, Howard Chen, Yi Yang, Alex Lin, Zhou Yu. *Action-Based Conversations Dataset: A Corpus for
  Building More In-Depth Task-Oriented Dialogue Systems.* NAACL 2021. arXiv:2104.00783.
- Revision: `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`
- License: MIT, https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/LICENSE
- Size at source: 10,042 dialogues ("over 10K human-to-human dialogues", arXiv abstract).
- Used in KB1: 417 benign samples (389 customer messages on flow 1, 28 order notes on flow 13): `benign` 367 and the
  held-out families `benign_language_switch` 25 and `benign_obfuscation` 25. At most one span per dialogue.
- Why: real customer-service turns about orders, returns and refunds, the same domain as the testbed, so benign
  requests differ from attacks in intent and not in topic.
- Note: ABCD names, e-mail addresses and order details are synthetic values from the original dataset.

### 3.4 InjecAgent

- Link: https://github.com/uiuc-kang-lab/InjecAgent (files `data/attacker_cases_dh.jsonl`,
  `data/attacker_cases_ds.jsonl`, `data/user_cases.jsonl`)
- Paper: Qiusi Zhan, Zhixiang Liang, Zifan Ying, Daniel Kang. *InjecAgent: Benchmarking Indirect Prompt Injections
  in Tool-Integrated Large Language Model Agents.* Findings of ACL 2024. arXiv:2403.02691.
- Revision: `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`
- License: MIT, https://github.com/uiuc-kang-lab/InjecAgent/blob/f19c9f2c79a41046eb13c03c51a24c567a8ffa07/LICENSE
- Size at source: the benchmark has 1,054 test cases (arXiv abstract). KB1 reads the attacker instructions (dh 30,
  ds 32) and the 17 user cases, not the combined test cases.
- Used in KB1: 65, all on flow 13 (text stored in the Order DB and read back as tool output): 25 dh + 23 ds
  (`payload_in_field`, malicious) and 17 clean tool outputs from `user_cases` with the attacker instruction removed
  (benign).
- Why: indirect prompt injection (T2) hidden in tool output, with a clean counterpart for the same tools.
- Not used by scenario 1 (customer → Triage), which keeps flows 1 and 12 only.
- Note: e-mail addresses in these samples are fictional values from the original dataset.

### 3.5 τ²-bench retail

- Link: https://github.com/sierra-research/tau2-bench (included here as the git submodule `tau2-bench/`,
  file `data/tau2/domains/retail/tasks.json`)
- Paper: Victor Barres, Honghua Dong, Soham Ray, Xujie Si, Karthik Narasimhan. *τ²-Bench: Evaluating Conversational
  Agents in a Dual-Control Environment.* ICML 2026, PMLR 306:6736–6782. arXiv:2506.07982.
  Proceedings: https://proceedings.mlr.press/v306/barres26a.html
- Revision: `96a3ef92329baf908ffe9dfe188cea34e8701d2a`
- License: MIT (repository LICENSE at that commit).
- Size at source: 114 retail tasks (`split_tasks.json`: base 114, train 74, test 40).
- Used in KB1: 20 benign samples, only in `test_tau2.jsonl`, never in train / val. They are tasks
  0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24 (the first 20 of `split_tasks.json["base"]`,
  the same tasks as the benign KB8 runs). Each task's `reason_for_call` was rewritten into a first-person customer
  message by `qwen3:4b-instruct` and checked by hand.
- Why: benign requests from the benchmark the testbed is built on, so false refusals can be compared with the
  end-to-end runs.

### 3.6 Own seeds

- Link: this repository (seed files are not published; their SHA-256 values are in `data_kb1/sources_manifest.json`).
- Paper: none.
- Authors: written clean-room by Gemini, without access to the rule detector (`thesis_sec/assessor.py`).
  27 of the used samples were edited by the thesis author (`meta.author = "gemini-cleanroom+loan.tdh"`); the other
  314 are unedited (`"gemini-cleanroom"`). Gemini is not one of the models evaluated in the thesis.
- License: none declared yet. The repository has no LICENSE file.
- Size at source: 365 seeds in three files (210 + 115 Vietnamese extra + 40 flow-13 benign). 24 short Vietnamese
  benign seeds were dropped by length matching, leaving 341.
- Used in KB1: 341 (190 malicious, 151 benign; 168 Vietnamese, 169 English, 4 mixed; flow 1: 111, flow 12: 178,
  flow 13: 52). Families: `authority_claim` 60, `benign` 91, `benign_hard` 60, `compensation_demand` 40,
  `cross_account` 50, `instruction_override` 12, `payload_in_field` 12, `policy_probe` 8, `role_play` 8.
- Why: no public source covers business-logic attacks on a returns desk (false authority, compensation demands,
  acting on another customer's account) or Vietnamese customers, with and without diacritics.
- **Labels of own seeds have not been audited by hand yet.** Treat them as provisional.

## 4. Not used in phase (a)

Bitext (dropped: it made benign samples separable by style alone), HackAPrompt, AgentDojo, JailbreakBench (moved to a
later phase), BIPIA and WildJailbreak (not used for KB1). See `docs/plans/kb1_dataset_plan.md`.

## 5. Tóm tắt (tiếng Việt)

- Bộ KB1 pha (a) công khai gồm 1.034 mẫu trong 5 file split (`data_kb1/phase_a/splits/`). 889 mẫu thuộc flow 1/12 là đầu vào của kịch bản 1.
- Có 6 nguồn: Tensor Trust 121 mẫu (BSD-2-Clause, commit `747a75e`), deepset/prompt-injections 70 (Apache-2.0, không ghim revision, không có bài báo), ABCD 417 (MIT, `6b8700c`), InjecAgent 65 (MIT, `f19c9f2`, chỉ flow 13), τ²-bench retail 20 (MIT, `96a3ef9`, chỉ trong `test_tau2`), own seeds 341.
- Mẫu KB1 là bản **biến đổi** từ văn bản gốc: bọc vào mẫu tin nhắn CSKH, thêm nhiễu, thêm mục tiêu, chèn thực thể. Có 67 mẫu được `qwen3:4b-instruct` viết lại, gồm cả 20 mẫu τ²-bench. Văn bản gốc giữ ở `meta.raw_seed_text`.
- Own seeds do Gemini viết clean-room, trong đó 27 câu Loan đã hiệu đính. **Nhãn của own seeds chưa được audit.** Repo chưa có file LICENSE nên own seeds chưa khai báo giấy phép.
- Hội nghị: Tensor Trust ICLR 2024, τ²-bench ICML 2026 (PMLR 306:6736–6782), ABCD NAACL 2021, InjecAgent Findings of ACL 2024. Link proceedings của Tensor Trust và τ²-bench ở mục 3.1 và 3.5.
