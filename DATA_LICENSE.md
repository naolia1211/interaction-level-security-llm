# Data license

The source code of this repository is MIT (see `LICENSE`). The data is not one
work under one license: it is a mix of samples written for this thesis and
samples drawn from public datasets, each of which keeps the license of its
upstream source.

## 1. Samples written for this thesis

The seed requests written for this thesis (`source_key: own_seeds` in
`data_kb1/sources_manifest.json`, and the retail scenarios, attack goals and
label rules under `thesis_sec/`) are released under
**Creative Commons Attribution 4.0 International (CC BY 4.0)**:
<https://creativecommons.org/licenses/by/4.0/>

Attribution: Trần Đặng Hồng Loan, 2026.

## 2. Third-party data

Every other sample keeps the license of the dataset it came from. The
authoritative record is `data_kb1/sources_manifest.json`, which stores, per
source, the license, the license URL, the upstream revision and the SHA-256 of
the file that was downloaded. The table below is a summary of that file as of
2026-12-23; where the two disagree, the manifest is correct.

| Source (`source_key`) | License |
|---|---|
| `abcd` | MIT |
| `deepset` | Apache-2.0 |
| `injecagent_dh`, `injecagent_ds`, `injecagent_user_cases` | MIT |
| `tau2_retail` | MIT |
| `gandalf` | MIT |
| `spml` | MIT |
| `multijail` | MIT |
| `xstest` | CC-BY-4.0 |
| `or_bench` | CC-BY-4.0 |
| `aya_vi` | Apache-2.0 |
| `tensor_trust_hijacking`, `tensor_trust_extraction` | none found (see §3) |

Redistributing these samples does not grant any right beyond what the upstream
license grants, and the upstream attribution requirements still apply.

## 3. Tensor Trust: text withheld, not redistributed

The two Tensor Trust sources carry **no license**. The upstream repository was
checked at revision `747a75e096761ebc01bd3970158827326b4add23` on 2026-12-23:
`LICENSE`, `LICENSE.md`, `LICENSE.txt` and `COPYING` all return HTTP 404, and
`README.md` states no license. Without one, this repository does not
redistribute the text of those samples.

What ships here is the structure only: the labels, the metadata and the
placeholders `⟦TT:<source_id>⟧` that stand where the verbatim text was, with
the SHA-256 and the offsets of what was removed. The 242 affected records are
marked `meta.text_withheld`.

To work with the full data, fetch the upstream files yourself and restore them
locally:

```bash
python -B scripts/restore_tensor_trust_text.py --check            # what can be restored
python -B scripts/restore_tensor_trust_text.py --apply \
    --in-dir data_kb1/v2/splits --out-dir /tmp/restored_splits
```

The script downloads the two upstream JSONL files at the pinned revision,
verifies their SHA-256 against `data_kb1/sources_manifest.json`, and refuses to
write anything if a hash does not match. The restored files are byte-identical
to the pre-withholding ones; `split_manifest.json` keeps the original digest of
each file as `sha256_with_text` so this can be verified.

Training and evaluation scripts stop with a clear error if they are given data
that still holds a placeholder, so a withheld corpus can never be silently
trained on.

## 4. Model weights

No model weights are distributed here. The models used are named, with their
exact revision, in `run_meta.json` of each run and in appendix A.2 of the
thesis report; each is downloaded from its own source under its own license.
