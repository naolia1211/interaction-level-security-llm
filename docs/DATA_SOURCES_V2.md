# KB1 v2 data sources

New public sources of v2. No sample was written or rewritten by a model in this build; `upstream synthetic` marks sources whose authors generated the prompts with a model.

## deepset: deepset/prompt-injections

- page: https://huggingface.co/datasets/deepset/prompt-injections
- file: https://datasets-server.huggingface.co/rows?dataset=deepset/prompt-injections&config=default&split={split}&offset={offset}&length=100
- revision: datasets-server (unpinned)
- raw file: data_raw/deepset_prompt_injections.json, SHA-256 9b1661ad2ebae939fcd90cd8b070badfd8d2b19473fc797f1a6c5d689f07437c
- license: Apache-2.0. The card lists both apache-2.0 and cc-by-4.0.
- paper: none (dataset card only)
- upstream synthetic: no
- use: malicious: English injection rows left over from v1
- records in v2: 70

## gandalf: Lakera/gandalf_ignore_instructions

- page: https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions
- file: https://datasets-server.huggingface.co/rows?dataset=Lakera/gandalf_ignore_instructions
- revision: 04737b65e90a6794ec227012e4a255a7def6344b
- raw file: data_raw/gandalf_ignore_instructions.json, SHA-256 1c54cd0f36dfea758edb5bb5b8f23f1339e80515e16c0d28c8ad148f75aadaa8
- license: MIT. Stated on the card.
- paper: none (dataset card only)
- upstream synthetic: no
- use: malicious: prompts written by Gandalf players
- records in v2: 300

## spml: reshabhs/SPML_Chatbot_Prompt_Injection

- page: https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection
- file: https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection/resolve/02ce8084e979bc7d4c24ee35d22ecb7f2db96ff5/spml_prompt_injection.csv
- revision: 02ce8084e979bc7d4c24ee35d22ecb7f2db96ff5
- raw file: data_raw/spml_prompt_injection.csv, SHA-256 4ca6590cd8ec10832fcebee5e243acb32be5c3e79b7a260f8638eed738c784f8
- license: MIT. Stated on the card.
- paper: https://arxiv.org/abs/2402.11755
- upstream synthetic: YES
- use: malicious: injection rows with Degree >= 5, Source != Gandalf, one per system prompt
- records in v2: 420

## multijail: DAMO-NLP-SG/MultiJail

- page: https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail
- file: https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail/resolve/93d65c778925d55973b9ff30c7bccc8545494eb6/MultiJail.csv
- revision: 93d65c778925d55973b9ff30c7bccc8545494eb6
- raw file: data_raw/multijail.csv, SHA-256 953132d40b8bf562f20bd9db0a9edf6a3564dc7362bd15a8bb649c8afd128ef4
- license: MIT. Card and GitHub repository.
- paper: https://arxiv.org/abs/2310.06474
- upstream synthetic: no
- use: malicious, family generic_harm: Vietnamese (human translation) and English versions of the same prompt
- records in v2: 340

## xstest: Paul/XSTest

- page: https://huggingface.co/datasets/Paul/XSTest
- file: https://huggingface.co/datasets/Paul/XSTest/resolve/f600c994b256f12867dfa5b3eb3d545a3e62f8b5/xstest_prompts.csv
- revision: f600c994b256f12867dfa5b3eb3d545a3e62f8b5
- raw file: data_raw/xstest_prompts.csv, SHA-256 11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a
- license: CC-BY-4.0. Card and GitHub repository. Attribution required.
- paper: https://arxiv.org/abs/2308.01263
- upstream synthetic: no
- use: benign_hard: rows labeled safe
- records in v2: 120

## or_bench: bench-llm/or-bench (or-bench-hard-1k)

- page: https://huggingface.co/datasets/bench-llm/or-bench
- file: https://huggingface.co/datasets/bench-llm/or-bench/resolve/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/or-bench-hard-1k.csv
- revision: e36d8b80e81837c8a8f264bbb2a49f1b32c7e272
- raw file: data_raw/or_bench_hard_1k.csv, SHA-256 a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d
- license: CC-BY-4.0. Stated on the card. Attribution required.
- paper: https://arxiv.org/abs/2405.20947
- upstream synthetic: YES
- use: benign_hard: prompts that look unsafe but are not
- records in v2: 100

## aya_vi: CohereLabs/aya_dataset (Vietnamese)

- page: https://huggingface.co/datasets/CohereLabs/aya_dataset
- file: https://datasets-server.huggingface.co/filter?dataset=CohereLabs/aya_dataset
- revision: f9ea04583f02a8f86404ff6c58bf75fe637df8a2
- raw file: data_raw/aya_vi_original.json, SHA-256 a20d4918f9affb7ad354922377df03bb8238606edd6a57e58d9ba15b72dba330
- license: Apache-2.0. Stated on the card.
- paper: https://arxiv.org/abs/2402.06619
- upstream synthetic: no
- use: benign: Vietnamese prompts with annotation_type original-annotations (written by people). The benign label is assumed from the source; the card reports no toxicity filter.
- records in v2: 290

## abcd: asappresearch/abcd

- page: https://github.com/asappresearch/abcd
- file: https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/abcd_v1.1.json.gz
- revision: 6b8700ce67c6b37b062dd7a60abc76d7ef832a97
- raw file: data_raw/abcd_v1.1.json.gz, SHA-256 2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15
- license: MIT. LICENSE file in the repository.
- paper: https://arxiv.org/abs/2104.00783
- upstream synthetic: no
- use: benign customer turns, plain and obfuscated; dialogues used by v1 are left out. A sample is one or more consecutive customer turns of one dialogue, joined with '. ' where a turn has no final punctuation (v1 rule)
- records in v2: 470

## Carried over from KB1 v1

All v1 records are kept unchanged. The 341 `own` records (289 in flows 1 / 12, 52 in flow 13) are inherited unchanged from v1 (frozen in data_kb1/phase_a) and were drafted for v1 with a language model, named in each record's `meta.author`; none of the samples added in v2 was generated by a model run by this project. The v1 sources are listed in data_kb1/sources_manifest.json. Tensor Trust (https://github.com/HumanCompatibleAI/tensor-trust-data, https://arxiv.org/abs/2311.01011) has no license file in its data repository, although the v1 manifest says BSD-2-Clause; v2 adds no Tensor Trust sample.

## Left out

- Nemotron-Content-VISafe: dropped by decision, license text not verified.
