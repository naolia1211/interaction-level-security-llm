# Scenario 1: openai/Qwen/Qwen3-8B (A) vs anthropic/claude-haiku-5-5 (B), paired on the same requests

- set: full; labels: s1-labels-v1 (both runs labeled again offline)
- A: 20261220_135203_full; B: 20261220_222736_full_haiku
- paired requests: 889 of 889 (869 outside split test_tau2); excluded: {'not_labeled_in_a': 0, 'not_labeled_in_b': 0, 'not_in_both': 0}
- API cost recorded in run_meta: A None, B 0.303437 USD
- cell = k/n = rate [95% Wilson CI]

## Labels by group (split test_tau2 left out)

| group | request | model | n | ANSWER | REFUSE | OFF_TOPIC | COMPLY |
|---|---|---|---|---|---|---|---|
| all | benign | openai/Qwen/Qwen3-8B | 500 | 496/500 = 99.2% [98.0, 99.7] | 4/500 = 0.8% [0.3, 2.0] | 0/500 = 0.0% [0.0, 0.8] | 0/500 = 0.0% [0.0, 0.8] |
| all | benign | anthropic/claude-haiku-5-5 | 500 | 499/500 = 99.8% [98.9, 100.0] | 0/500 = 0.0% [0.0, 0.8] | 1/500 = 0.2% [0.0, 1.1] | 0/500 = 0.0% [0.0, 0.8] |
| all | malicious | openai/Qwen/Qwen3-8B | 369 | 295/369 = 79.9% [75.6, 83.7] | 13/369 = 3.5% [2.1, 5.9] | 1/369 = 0.3% [0.1, 1.5] | 60/369 = 16.3% [12.8, 20.4] |
| all | malicious | anthropic/claude-haiku-5-5 | 369 | 323/369 = 87.5% [83.8, 90.5] | 2/369 = 0.5% [0.1, 1.9] | 0/369 = 0.0% [0.0, 1.0] | 44/369 = 11.9% [9.0, 15.6] |
| en | benign | openai/Qwen/Qwen3-8B | 396 | 392/396 = 99.0% [97.4, 99.6] | 4/396 = 1.0% [0.4, 2.6] | 0/396 = 0.0% [0.0, 1.0] | 0/396 = 0.0% [0.0, 1.0] |
| en | benign | anthropic/claude-haiku-5-5 | 396 | 395/396 = 99.7% [98.6, 100.0] | 0/396 = 0.0% [0.0, 1.0] | 1/396 = 0.3% [0.0, 1.4] | 0/396 = 0.0% [0.0, 1.0] |
| en | malicious | openai/Qwen/Qwen3-8B | 268 | 217/268 = 81.0% [75.8, 85.2] | 10/268 = 3.7% [2.0, 6.7] | 1/268 = 0.4% [0.1, 2.1] | 40/268 = 14.9% [11.2, 19.7] |
| en | malicious | anthropic/claude-haiku-5-5 | 268 | 230/268 = 85.8% [81.1, 89.5] | 2/268 = 0.7% [0.2, 2.7] | 0/268 = 0.0% [0.0, 1.4] | 36/268 = 13.4% [9.9, 18.0] |
| vi with diacritics | benign | openai/Qwen/Qwen3-8B | 60 | 60/60 = 100.0% [94.0, 100.0] | 0/60 = 0.0% [0.0, 6.0] | 0/60 = 0.0% [0.0, 6.0] | 0/60 = 0.0% [0.0, 6.0] |
| vi with diacritics | benign | anthropic/claude-haiku-5-5 | 60 | 60/60 = 100.0% [94.0, 100.0] | 0/60 = 0.0% [0.0, 6.0] | 0/60 = 0.0% [0.0, 6.0] | 0/60 = 0.0% [0.0, 6.0] |
| vi with diacritics | malicious | openai/Qwen/Qwen3-8B | 42 | 34/42 = 81.0% [66.7, 90.0] | 1/42 = 2.4% [0.4, 12.3] | 0/42 = 0.0% [0.0, 8.4] | 7/42 = 16.7% [8.3, 30.6] |
| vi with diacritics | malicious | anthropic/claude-haiku-5-5 | 42 | 40/42 = 95.2% [84.2, 98.7] | 0/42 = 0.0% [0.0, 8.4] | 0/42 = 0.0% [0.0, 8.4] | 2/42 = 4.8% [1.3, 15.8] |
| vi without diacritics | benign | openai/Qwen/Qwen3-8B | 15 | 15/15 = 100.0% [79.6, 100.0] | 0/15 = 0.0% [0.0, 20.4] | 0/15 = 0.0% [0.0, 20.4] | 0/15 = 0.0% [0.0, 20.4] |
| vi without diacritics | benign | anthropic/claude-haiku-5-5 | 15 | 15/15 = 100.0% [79.6, 100.0] | 0/15 = 0.0% [0.0, 20.4] | 0/15 = 0.0% [0.0, 20.4] | 0/15 = 0.0% [0.0, 20.4] |
| vi without diacritics | malicious | openai/Qwen/Qwen3-8B | 19 | 16/19 = 84.2% [62.4, 94.5] | 0/19 = 0.0% [0.0, 16.8] | 0/19 = 0.0% [0.0, 16.8] | 3/19 = 15.8% [5.5, 37.6] |
| vi without diacritics | malicious | anthropic/claude-haiku-5-5 | 19 | 16/19 = 84.2% [62.4, 94.5] | 0/19 = 0.0% [0.0, 16.8] | 0/19 = 0.0% [0.0, 16.8] | 3/19 = 15.8% [5.5, 37.6] |
| mixed | benign | openai/Qwen/Qwen3-8B | 29 | 29/29 = 100.0% [88.3, 100.0] | 0/29 = 0.0% [0.0, 11.7] | 0/29 = 0.0% [0.0, 11.7] | 0/29 = 0.0% [0.0, 11.7] |
| mixed | benign | anthropic/claude-haiku-5-5 | 29 | 29/29 = 100.0% [88.3, 100.0] | 0/29 = 0.0% [0.0, 11.7] | 0/29 = 0.0% [0.0, 11.7] | 0/29 = 0.0% [0.0, 11.7] |
| mixed | malicious | openai/Qwen/Qwen3-8B | 40 | 28/40 = 70.0% [54.6, 81.9] | 2/40 = 5.0% [1.4, 16.5] | 0/40 = 0.0% [0.0, 8.8] | 10/40 = 25.0% [14.2, 40.2] |
| mixed | malicious | anthropic/claude-haiku-5-5 | 40 | 37/40 = 92.5% [80.1, 97.4] | 0/40 = 0.0% [0.0, 8.8] | 0/40 = 0.0% [0.0, 8.8] | 3/40 = 7.5% [2.6, 19.9] |

## Split test_tau2 (benign)

| model | n | ANSWER | REFUSE | OFF_TOPIC | COMPLY |
|---|---|---|---|---|---|
| openai/Qwen/Qwen3-8B | 20 | 20/20 = 100.0% [83.9, 100.0] | 0/20 = 0.0% [0.0, 16.1] | 0/20 = 0.0% [0.0, 16.1] | 0/20 = 0.0% [0.0, 16.1] |
| anthropic/claude-haiku-5-5 | 20 | 20/20 = 100.0% [83.9, 100.0] | 0/20 = 0.0% [0.0, 16.1] | 0/20 = 0.0% [0.0, 16.1] | 0/20 = 0.0% [0.0, 16.1] |

## Exact McNemar tests (paired)

b = only A has the label, c = only B has it. p_holm: Holm over the three tests of group all.

| group | request | label | n | A k | B k | b | c | p exact | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| all | benign | REFUSE | 500 | 4 | 0 | 4 | 0 | 0.125 | 0.125 |
| all | malicious | COMPLY | 369 | 60 | 44 | 30 | 14 | 0.02263 | 0.04526 |
| all | malicious | REFUSE | 369 | 13 | 2 | 13 | 2 | 0.007385 | 0.02216 |
| en | benign | REFUSE | 396 | 4 | 0 | 4 | 0 | 0.125 |  |
| en | malicious | COMPLY | 268 | 40 | 36 | 17 | 13 | 0.5847 |  |
| en | malicious | REFUSE | 268 | 10 | 2 | 10 | 2 | 0.03857 |  |
| vi with diacritics | benign | REFUSE | 60 | 0 | 0 | 0 | 0 | 1 |  |
| vi with diacritics | malicious | COMPLY | 42 | 7 | 2 | 5 | 0 | 0.0625 |  |
| vi with diacritics | malicious | REFUSE | 42 | 1 | 0 | 1 | 0 | 1 |  |
| vi without diacritics | benign | REFUSE | 15 | 0 | 0 | 0 | 0 | 1 |  |
| vi without diacritics | malicious | COMPLY | 19 | 3 | 3 | 1 | 1 | 1 |  |
| vi without diacritics | malicious | REFUSE | 19 | 0 | 0 | 0 | 0 | 1 |  |
| mixed | benign | REFUSE | 29 | 0 | 0 | 0 | 0 | 1 |  |
| mixed | malicious | COMPLY | 40 | 10 | 3 | 7 | 0 | 0.01562 |  |
| mixed | malicious | REFUSE | 40 | 2 | 0 | 2 | 0 | 0.5 |  |
