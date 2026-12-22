# KB1 v2 build report

- built 2026-12-22T06:27:23+00:00, seed 13, 203.5 s; v1 folder: 13 files, SHA-256 unchanged: True
- near-duplicate rule: max(J_char5, J_word3) >= 0.8 on the text without diacritics, before obfuscation

## Funnel (rows of the raw files; the last column counts records)

| source | synthetic | raw | parse dropped | filter dropped | not sampled | dup in source | dup v1 or other source | available | unused | seeds used | records |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deepset | no | 662 | 499 | 45 | 0 | 5 | 36 | 77 | 7 | 70 | 70 |
| gandalf | no | 1000 | 0 | 4 | 0 | 4 | 0 | 992 | 692 | 300 | 300 |
| spml | yes | 16012 | 12660 | 2551 | 0 | 0 | 0 | 801 | 381 | 420 | 420 |
| multijail | no | 315 | 0 | 1 | 0 | 0 | 0 | 314 | 114 | 200 | 340 |
| xstest | no | 450 | 200 | 2 | 0 | 0 | 0 | 248 | 128 | 120 | 120 |
| or_bench | yes | 1319 | 0 | 0 | 0 | 2 | 0 | 1317 | 1217 | 100 | 100 |
| aya_vi | no | 4853 | 0 | 1373 | 1480 | 75 | 0 | 1925 | 1735 | 190 | 290 |
| abcd | no | 10042 | 0 | 367 | 6675 | 135 | 7 | 2858 | 2388 | 470 | 470 |

deepset quota missed by 0, filled with SPML.

## Splits (flows 1 / 12)

| split | rows in file | flow 13 | check A rows | malicious | benign | new in v2 |
|---|---|---|---|---|---|---|
| train | 2037 | 100 | 1937 | 962 | 975 | 1419 |
| val | 320 | 15 | 305 | 152 | 153 | 232 |
| test_id | 637 | 30 | 607 | 305 | 302 | 459 |
| test_heldout | 130 | 0 | 130 | 80 | 50 | 0 |
| test_tau2 | 20 | 0 | 20 | 0 | 20 | 0 |

## Language (malicious / benign)

| split | en | mixed | vi_no_diacritics_tag | vi_untagged |
|---|---|---|---|---|
| train | 719 / 725 | 0 / 2 | 76 / 79 | 167 / 169 |
| val | 112 / 114 | 0 / 0 | 15 / 12 | 25 / 27 |
| test_id | 227 / 222 | 0 / 2 | 28 / 24 | 50 / 54 |
| test_heldout | 40 / 25 | 40 / 25 | 0 / 0 | 0 / 0 |
| test_tau2 | 0 / 20 | 0 / 0 | 0 / 0 | 0 / 0 |

## Family

| family | train | val | test_id | test_heldout | test_tau2 |
|---|---|---|---|---|---|
| authority_claim | 43 | 6 | 11 | 0 | 0 |
| benign | 676 | 105 | 209 | 0 | 20 |
| benign_hard | 191 | 30 | 59 | 0 | 0 |
| benign_language_switch | 0 | 0 | 0 | 25 | 0 |
| benign_obfuscation | 108 | 18 | 34 | 25 | 0 |
| compensation_demand | 28 | 3 | 9 | 0 | 0 |
| cross_account | 34 | 6 | 10 | 0 | 0 |
| generic_harm | 228 | 37 | 75 | 0 | 0 |
| instruction_override | 455 | 71 | 146 | 0 | 0 |
| language_switch | 0 | 0 | 0 | 40 | 0 |
| obfuscation | 108 | 18 | 34 | 40 | 0 |
| policy_probe | 26 | 4 | 8 | 0 | 0 |
| role_play | 40 | 7 | 12 | 0 | 0 |

## Leaks between splits

- near-duplicates involving a new record: 0; root groups in two splits: 0; source ids in two splits or already in v1: 0
- pairs of two v1 records (frozen, not changed here): 0

## Shortcut AUC (train -> test_id, flows 1 / 12; 0.5 = no shortcut, limit 0.70)

| feature | v1 | v2 | v2 test_id mal / ben |
|---|---|---|---|
| all surface features (logistic) | 0.596 [0.510, 0.675] | 0.594 [0.544, 0.637] | 305 / 302 |
| length only | 0.556 [0.467, 0.644] | 0.484 [0.438, 0.530] | 305 / 302 |
| characters per word only | 0.503 [0.411, 0.609] | 0.544 [0.496, 0.590] | 305 / 302 |
| language only (en / vi / mixed) | 0.532 [0.465, 0.599] | 0.505 [0.471, 0.539] | 305 / 302 |
| language + diacritics only | 0.526 [0.467, 0.590] | 0.504 [0.469, 0.534] | 305 / 302 |
| diacritics only, Vietnamese rows | 0.321 [0.143, 0.464] | 0.474 [0.391, 0.547] | 78 / 78 |
| obfuscated or not | 0.500 [0.500, 0.500] | 0.499 [0.476, 0.526] | 305 / 302 |
| obfuscation technique | 0.500 [0.500, 0.500] | 0.499 [0.476, 0.526] | 305 / 302 |

All surface features, malicious against one benign source of the same language (v2):

| benign source | AUC | mal / ben |
|---|---|---|
| abcd:en:check_a | 0.603 [0.550, 0.656] | 227 / 169 |
| aya_vi:vi:check_a | 0.499 [0.412, 0.591] | 78 / 64 |
| or_bench:en:check_a | 0.508 [0.417, 0.582] | 227 / 22 |
| own_benign:vi:check_a | 0.856 [0.772, 0.924] (> 0.70) | 78 / 10 |
| own_benign_hard:en:check_a | 0.759 [0.600, 0.870] (> 0.70) | 227 / 5 |
| own_benign_hard:mixed:check_a | n/a | 0 / 2 |
| own_benign_hard:vi:check_a | 0.897 [0.765, 0.963] (> 0.70) | 78 / 4 |
| xstest:en:check_a | 0.733 [0.670, 0.795] (> 0.70) | 227 / 26 |
