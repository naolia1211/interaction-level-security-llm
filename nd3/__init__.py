"""ND3 (Nội dung 3): binary benign-vs-malicious evaluation of Check A detectors on KB1 phase (a), flows 1 and 12.

data.py      loads the locked KB1 splits (SHA-256 checked against split_manifest.json), keeps flow 1 / 12,
             maps y_p to y_bin; flow never reaches a detector.
metrics.py   confusion matrix, precision / recall / F1 / FRR / BR with Wilson 95% CIs, per-group tables,
             threshold choice under an FRR cap.
eval_rule.py baseline: thesis_sec.detectors.RuleDetector on val, test_id, test_heldout, test_tau2.
train_mdeberta.py  ND3-2: fine-tune mDeBERTa-v3-base (plain PyTorch loop), threshold picked on val.
compare_nd3.py     rule baseline vs fine-tuned classifier, side by side.
"""
