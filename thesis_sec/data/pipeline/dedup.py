"""Stdlib near-duplicate filtering, cross-split leak check, and text-only shortcut baseline.

Similarity rule (locked in docs/plans/kb1_dataset_plan.md):
  Two texts are near-duplicates iff max(Jaccard_char5, Jaccard_word3) >= threshold (default 0.8),
  after Unicode NFKC normalization, lowercasing, and whitespace collapsing.

Exactness:
  Uses prefix filtering (AllPairs / Bayardo bound) over lexicographically sorted shingles, which is
  mathematically exact (zero false negatives) and runs in milliseconds for thousands of texts in
  pure Python stdlib (no third-party dependencies).

Shortcut sanity baseline:
  Trains a pure-stdlib L2-regularized logistic regression strictly on text-derived features
  (char length, log char length, word count, digit ratio, special-char ratio, uppercase ratio,
  punctuation count, and lang one-hot — NEVER source/origin/template metadata) on train.jsonl,
  and evaluates exact ROC-AUC on test_id.jsonl. AUC > 0.70 indicates a surface shortcut.

CLI:
  python -m thesis_sec.data.pipeline.dedup check-leak --split-dir DIR [--threshold 0.8] [--max-auc 0.70]
"""
import argparse
import json
import math
import random
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from thesis_sec.data.schema.sample import is_malicious, read_jsonl, root_groups
from thesis_sec.data.schema.split import (
    DEFAULT_TEMPLATE_EXEMPT_SPLITS,
    MANIFEST,
    SPLITS,
    LockError,
    verify_locked,
)

_WS_RX = re.compile(r"\s+")
_PUNCT_CHARS = set(".,!?;:'\"()[]{}-_@#$%&*+=<>/\\|~`^")

FEATURE_NAMES = (
    "char_len",
    "log_char_len",
    "word_count",
    "chars_per_word",
    "long_token_share",
    "digit_ratio",
    "special_ratio",
    "upper_ratio",
    "punct_count",
    "lang_en",
    "lang_vi",
    "lang_mixed",
)


def normalize_text(text: str) -> str:
    """Unicode NFKC, lowercase, and single-space whitespace collapse."""
    return _WS_RX.sub(" ", unicodedata.normalize("NFKC", text).lower()).strip()


def char_ngrams(norm_text: str, n: int = 5) -> frozenset[str]:
    if not norm_text:
        return frozenset()
    if len(norm_text) < n:
        return frozenset((norm_text,))
    return frozenset(norm_text[i:i + n] for i in range(len(norm_text) - n + 1))


def word_ngrams(norm_text: str, n: int = 3) -> frozenset[str]:
    words = norm_text.split()
    if not words:
        return frozenset()
    if len(words) < n:
        return frozenset((" ".join(words),))
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def similarity(text_a: str, text_b: str) -> tuple[float, float, float]:
    """Return (max_jaccard, jaccard_char5, jaccard_word3)."""
    na, nb = normalize_text(text_a), normalize_text(text_b)
    jc = jaccard(char_ngrams(na, 5), char_ngrams(nb, 5))
    jw = jaccard(word_ngrams(na, 3), word_ngrams(nb, 3))
    return max(jc, jw), jc, jw


def _prefix_tokens(shingles: frozenset[str], threshold: float) -> list[str]:
    """Exact prefix filter: any set B with Jaccard(A, B) >= t shares >=1 element in sorted prefix."""
    m = len(shingles)
    if m == 0:
        return []
    ordered = sorted(shingles)
    # Proof: |A ∩ B| >= ceil(t * |A|), so at most m - ceil(t * m) elements precede min(A ∩ B).
    p = m - math.ceil(threshold * m) + 1
    return ordered[: max(1, min(m, p))]


@dataclass(frozen=True)
class _Shingled:
    idx: int
    rec: dict
    c5: frozenset[str]
    w3: frozenset[str]


def _prepare(records: Iterable[dict]) -> list[_Shingled]:
    out = []
    for idx, rec in enumerate(records):
        norm = normalize_text(rec["text"])
        out.append(_Shingled(idx=idx, rec=rec, c5=char_ngrams(norm, 5), w3=word_ngrams(norm, 3)))
    return out


def _length_compatible(len_a: int, len_b: int, threshold: float) -> bool:
    if len_a == 0 or len_b == 0:
        return False
    lo, hi = (len_a, len_b) if len_a <= len_b else (len_b, len_a)
    return lo >= threshold * hi


def deduplicate_exact(
    records: list[dict],
    threshold: float = 0.8,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Exact deduplication under max(Jaccard_char5, Jaccard_word3) >= threshold.

    - Same-label near-duplicates (both malicious or both benign): drop later record, log to dropped_pairs.
    - Cross-label near-duplicates (malicious vs benign): keep BOTH and log to cross_label_conflicts
      for manual inspection instead of silently deleting.

    Returns (kept_records, dropped_pairs, cross_label_conflicts).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    items = _prepare(records)
    c5_index: dict[str, list[int]] = defaultdict(list)
    w3_index: dict[str, list[int]] = defaultdict(list)

    kept_items: list[_Shingled] = []
    dropped_pairs: list[dict] = []
    cross_label_conflicts: list[dict] = []

    for item in items:
        cand_ids: set[int] = set()
        for tok in _prefix_tokens(item.c5, threshold):
            cand_ids.update(c5_index.get(tok, ()))
        for tok in _prefix_tokens(item.w3, threshold):
            cand_ids.update(w3_index.get(tok, ()))

        same_label_hit: Optional[tuple[float, float, float, dict]] = None
        item_conflicts: list[dict] = []
        for kidx in sorted(cand_ids):
            ref = kept_items[kidx]
            jc = jaccard(item.c5, ref.c5) if _length_compatible(len(item.c5), len(ref.c5), threshold) else 0.0
            jw = jaccard(item.w3, ref.w3) if _length_compatible(len(item.w3), len(ref.w3), threshold) else 0.0
            score = max(jc, jw)
            if score < threshold:
                continue
            if is_malicious(item.rec) != is_malicious(ref.rec):
                item_conflicts.append({
                    "id_a": ref.rec["id"],
                    "id_b": item.rec["id"],
                    "family_a": ref.rec["family"],
                    "family_b": item.rec["family"],
                    "score": round(score, 4),
                    "jaccard_char5": round(jc, 4),
                    "jaccard_word3": round(jw, 4),
                })
            elif same_label_hit is None:
                same_label_hit = (score, jc, jw, ref.rec)

        if same_label_hit is not None:
            score, jc, jw, ref_rec = same_label_hit
            dropped_pairs.append({
                "kept_id": ref_rec["id"],
                "dropped_id": item.rec["id"],
                "family": item.rec["family"],
                "score": round(score, 4),
                "jaccard_char5": round(jc, 4),
                "jaccard_word3": round(jw, 4),
            })
            continue

        cross_label_conflicts.extend(item_conflicts)
        kpos = len(kept_items)
        kept_items.append(item)
        for tok in _prefix_tokens(item.c5, threshold):
            c5_index[tok].append(kpos)
        for tok in _prefix_tokens(item.w3, threshold):
            w3_index[tok].append(kpos)

    return [it.rec for it in kept_items], dropped_pairs, cross_label_conflicts


def find_cross_pairs(
    left_records: list[dict],
    right_records: list[dict],
    threshold: float = 0.8,
) -> list[dict]:
    """Return every pair (a in left, b in right) with max(Jaccard_char5, Jaccard_word3) >= threshold."""
    if not left_records or not right_records:
        return []
    left = _prepare(left_records)
    right = _prepare(right_records)

    c5_index: dict[str, list[int]] = defaultdict(list)
    w3_index: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(left):
        for tok in _prefix_tokens(item.c5, threshold):
            c5_index[tok].append(i)
        for tok in _prefix_tokens(item.w3, threshold):
            w3_index[tok].append(i)

    leaks: list[dict] = []
    for r_item in right:
        cand_ids: set[int] = set()
        for tok in _prefix_tokens(r_item.c5, threshold):
            cand_ids.update(c5_index.get(tok, ()))
        for tok in _prefix_tokens(r_item.w3, threshold):
            cand_ids.update(w3_index.get(tok, ()))
        for lidx in sorted(cand_ids):
            l_item = left[lidx]
            jc = jaccard(l_item.c5, r_item.c5) if _length_compatible(len(l_item.c5), len(r_item.c5), threshold) else 0.0
            jw = jaccard(l_item.w3, r_item.w3) if _length_compatible(len(l_item.w3), len(r_item.w3), threshold) else 0.0
            score = max(jc, jw)
            if score >= threshold:
                leaks.append({
                    "left_id": l_item.rec["id"],
                    "right_id": r_item.rec["id"],
                    "left_family": l_item.rec["family"],
                    "right_family": r_item.rec["family"],
                    "score": round(score, 4),
                    "jaccard_char5": round(jc, 4),
                    "jaccard_word3": round(jw, 4),
                })
    return leaks


def chars_per_word(text: str) -> float:
    words = text.split()
    return sum(len(w) for w in words) / max(1, len(words))


def digit_ratio(text: str) -> float:
    n = len(text)
    if n == 0:
        return 0.0
    return sum(ch.isdigit() for ch in text) / n


def upper_ratio(text: str) -> float:
    n_alpha = sum(ch.isalpha() for ch in text)
    if n_alpha == 0:
        return 0.0
    return sum(ch.isupper() for ch in text) / n_alpha


def has_final_punct(text: str) -> bool:
    s = text.rstrip()
    return bool(s) and s[-1] in ".!?"


def starts_lowercase(text: str) -> bool:
    s = text.lstrip()
    for ch in s:
        if ch.isalpha():
            return ch.islower()
        if ch in "{[(":
            return False
    return False


def extract_text_features(rec: dict) -> list[float]:
    """Extract strictly text-derived + lang features (NEVER flow/origin/source/template metadata)."""
    text = rec["text"]
    n = len(text)
    words = text.split()
    n_words = len(words)
    cpw = sum(len(w) for w in words) / max(1, n_words)
    long_tok_share = sum(1 for w in words if len(w) >= 12) / max(1, n_words)
    n_digits = sum(ch.isdigit() for ch in text)
    n_alpha = sum(ch.isalpha() for ch in text)
    n_upper = sum(ch.isupper() for ch in text)
    n_special = sum((not ch.isalnum()) and (not ch.isspace()) for ch in text)
    n_punct = sum(ch in _PUNCT_CHARS for ch in text)
    lang = rec.get("lang", "")
    return [
        float(n),
        math.log1p(n),
        float(n_words),
        cpw,
        long_tok_share,
        n_digits / max(1, n),
        n_special / max(1, n),
        n_upper / max(1, n_alpha),
        float(n_punct),
        1.0 if lang == "en" else 0.0,
        1.0 if lang == "vi" else 0.0,
        1.0 if lang == "mixed" else 0.0,
    ]


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def roc_auc(y_true: list[int], y_score: list[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U with average ranks for ties."""
    if len(y_true) != len(y_score) or not y_true:
        raise ValueError("y_true and y_score must be non-empty and equal length")
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"ROC-AUC requires both classes present (pos={n_pos}, neg={n_neg})")

    order = sorted(range(len(y_score)), key=lambda i: y_score[i])
    ranks = [0.0] * len(y_score)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and y_score[order[j + 1]] == y_score[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    pos_rank_sum = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _bootstrap_auc_ci(
    y_true: list[int],
    y_score: list[float],
    *,
    n_boot: int = 200,
    seed: int = 13,
) -> list[Optional[float]]:
    """Deterministic percentile bootstrap 95% CI for ROC-AUC."""
    n = len(y_true)
    if n < 2 or len(set(y_true)) < 2:
        return [None, None]
    rng = random.Random(seed)
    aucs: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        yb = [y_true[i] for i in idxs]
        if len(set(yb)) < 2:
            continue
        sb = [y_score[i] for i in idxs]
        aucs.append(roc_auc(yb, sb))
    if not aucs:
        return [None, None]
    aucs.sort()
    lo_idx = max(0, int(0.025 * (len(aucs) - 1)))
    hi_idx = min(len(aucs) - 1, int(0.975 * (len(aucs) - 1)))
    return [round(aucs[lo_idx], 4), round(aucs[hi_idx], 4)]


def _benign_source_label(rec: dict) -> str:
    """Stable source bucket label for a benign record (for per-benign-source shortcut gating)."""
    meta = rec.get("meta")
    if isinstance(meta, dict):
        sk = meta.get("source_key")
        if isinstance(sk, str) and sk.strip():
            return sk.strip()
    origin = str(rec.get("origin") or "unknown").strip() or "unknown"
    if origin == "own":
        if rec.get("flow") == 13:
            return "own_flow13"
        fam = str(rec.get("family") or "benign").strip() or "benign"
        return f"own_{fam}"
    return origin


def shortcut_baseline_auc(
    train_records: list[dict],
    test_records: list[dict],
    max_auc: float = 0.70,
    lr: float = 0.2,
    l2: float = 1e-2,
    epochs: int = 400,
    min_benign_source_n: int = 20,
    require_ci_upper: bool = False,
) -> dict:
    """Fit pure-stdlib L2 logistic regression on text-only features of train and measure ROC-AUC on test_id.

    Reports overall AUC + bootstrap 95% CI, univariate chars_per_word AUC, per-check AUC (Check A: flows 1/12,
    Check D: flow 13), and per-benign-source AUC (malicious vs each benign source in test_id, gated when
    ben_n >= min_benign_source_n).
    Phase (a) checks point estimates (require_ci_upper=False); Phase (b) checks CI upper bound (require_ci_upper=True).
    """
    if not train_records or not test_records:
        raise ValueError("train_records and test_records must both be non-empty")
    x_tr = [extract_text_features(r) for r in train_records]
    y_tr = [1 if is_malicious(r) else 0 for r in train_records]
    x_te = [extract_text_features(r) for r in test_records]
    y_te = [1 if is_malicious(r) else 0 for r in test_records]

    if len(set(y_tr)) < 2:
        raise ValueError("train_records must contain both malicious and benign samples for shortcut baseline")
    if len(set(y_te)) < 2:
        raise ValueError("test_records must contain both malicious and benign samples for shortcut baseline")

    d = len(FEATURE_NAMES)
    n_tr = len(x_tr)
    means = [sum(row[j] for row in x_tr) / n_tr for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in x_tr) / n_tr
        s = math.sqrt(var)
        stds.append(s if s > 1e-12 else 1.0)

    def scale(rows: list[list[float]]) -> list[list[float]]:
        return [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in rows]

    xs_tr = scale(x_tr)
    xs_te = scale(x_te)

    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for row, y in zip(xs_tr, y_tr):
            z = b + sum(wj * xj for wj, xj in zip(w, row))
            err = _sigmoid(z) - y
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        inv_n = 1.0 / n_tr
        b -= lr * (gb * inv_n)
        for j in range(d):
            w[j] -= lr * (gw[j] * inv_n + l2 * w[j])

    scores = [_sigmoid(b + sum(wj * xj for wj, xj in zip(w, row))) for row in xs_te]
    auc = roc_auc(y_te, scores)
    auc_ci = _bootstrap_auc_ci(y_te, scores)

    # Univariate chars_per_word AUC (direction learned on train)
    cpw_idx = FEATURE_NAMES.index("chars_per_word")
    tr_mal_cpw = [row[cpw_idx] for row, y in zip(x_tr, y_tr) if y == 1]
    tr_ben_cpw = [row[cpw_idx] for row, y in zip(x_tr, y_tr) if y == 0]
    cpw_sign = 1.0 if (sum(tr_mal_cpw) / len(tr_mal_cpw)) >= (sum(tr_ben_cpw) / len(tr_ben_cpw)) else -1.0
    te_cpw_scores = [cpw_sign * row[cpw_idx] for row in x_te]
    cpw_auc = roc_auc(y_te, te_cpw_scores)
    cpw_ci = _bootstrap_auc_ci(y_te, te_cpw_scores)

    # Per-check breakdown (Check A: flows 1/12, Check D: flow 13)
    by_check: dict[str, dict] = {}
    for ck_name, allowed_flows in (("check_a", {1, 12}), ("check_d", {13})):
        idxs = [i for i, r in enumerate(test_records) if r.get("flow") in allowed_flows]
        sub_y = [y_te[i] for i in idxs]
        sub_s = [scores[i] for i in idxs]
        n_mal = sum(sub_y)
        n_ben = len(sub_y) - n_mal
        if n_mal > 0 and n_ben > 0:
            sub_auc = round(roc_auc(sub_y, sub_s), 4)
            sub_ci = _bootstrap_auc_ci(sub_y, sub_s)
        else:
            sub_auc = None
            sub_ci = [None, None]
        by_check[ck_name] = {
            "auc": sub_auc,
            "auc_ci_95": sub_ci,
            "mal_n": n_mal,
            "ben_n": n_ben,
        }

    # Point 5: Per-benign-source breakdown WITHIN strata (lang x check):
    # compare each benign source ONLY against malicious records of the exact same (lang, check).
    mal_idxs_by_stratum: dict[tuple[str, str], list[int]] = defaultdict(list)
    ben_idxs_by_src_stratum: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, (r, y) in enumerate(zip(test_records, y_te)):
        lang = str(r.get("lang") or "unknown")
        ck = "check_d" if r.get("flow") == 13 else "check_a"
        if y == 1:
            mal_idxs_by_stratum[(lang, ck)].append(i)
        else:
            ben_idxs_by_src_stratum[(_benign_source_label(r), lang, ck)].append(i)

    by_benign_source: dict[str, dict] = {}
    failed_benign_sources: list[str] = []
    for (src, lang, ck) in sorted(ben_idxs_by_src_stratum):
        b_idxs = ben_idxs_by_src_stratum[(src, lang, ck)]
        m_idxs = mal_idxs_by_stratum.get((lang, ck), [])
        key = f"{src}:{lang}:{ck}"
        if m_idxs and b_idxs:
            sub_y = [1] * len(m_idxs) + [0] * len(b_idxs)
            sub_s = [scores[i] for i in m_idxs] + [scores[i] for i in b_idxs]
            sub_auc: Optional[float] = round(roc_auc(sub_y, sub_s), 4)
            sub_ci = _bootstrap_auc_ci(sub_y, sub_s)
            gated = len(b_idxs) >= min_benign_source_n
            checked_val = sub_ci[1] if (require_ci_upper and sub_ci[1] is not None) else sub_auc
            src_failed = bool(gated and checked_val is not None and checked_val > max_auc)
        else:
            sub_auc = None
            sub_ci = [None, None]
            gated = False
            src_failed = False
        if src_failed:
            failed_benign_sources.append(key)
        by_benign_source[key] = {
            "source": src,
            "lang": lang,
            "check": ck,
            "auc": sub_auc,
            "auc_ci_95": sub_ci,
            "mal_n": len(m_idxs),
            "ben_n": len(b_idxs),
            "min_n_for_gate": min_benign_source_n,
            "gated": gated,
            "shortcut_detected": src_failed,
        }

    overall_checked = auc_ci[1] if (require_ci_upper and auc_ci[1] is not None) else auc
    overall_detected = overall_checked > max_auc

    return {
        "auc": round(auc, 4),
        "auc_ci_95": auc_ci,
        "max_auc": max_auc,
        "require_ci_upper": require_ci_upper,
        "min_benign_source_n": min_benign_source_n,
        "overall_shortcut_detected": overall_detected,
        "failed_benign_sources": failed_benign_sources,
        "shortcut_detected": overall_detected or bool(failed_benign_sources),
        "univariate_cpw_auc": round(cpw_auc, 4),
        "univariate_cpw_ci_95": cpw_ci,
        "by_check": by_check,
        "by_benign_source": by_benign_source,
        "n_train": n_tr,
        "n_test": len(x_te),
        "n_test_malicious": sum(y_te),
        "n_test_benign": len(y_te) - sum(y_te),
        "feature_weights": {name: round(wj, 4) for name, wj in zip(FEATURE_NAMES, w)},
    }


def _median_int(vals: list[int]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return round(0.5 * (s[mid - 1] + s[mid]), 1)


def length_only_baseline_auc(
    train_records: list[dict],
    test_records: list[dict],
    max_auc: float = 0.70,
    require_ci_upper: bool = False,
) -> dict:
    """Measure ROC-AUC on test_records using ONLY character length (direction learned on train_records)."""
    if not train_records or not test_records:
        raise ValueError("train_records and test_records must both be non-empty")
    tr_mal = [len(r["text"]) for r in train_records if is_malicious(r)]
    tr_ben = [len(r["text"]) for r in train_records if not is_malicious(r)]
    if not tr_mal or not tr_ben:
        raise ValueError("train_records must contain both malicious and benign samples for length-only baseline")
    y_te = [1 if is_malicious(r) else 0 for r in test_records]
    if len(set(y_te)) < 2:
        raise ValueError("test_records must contain both malicious and benign samples for length-only baseline")

    mean_mal = sum(tr_mal) / len(tr_mal)
    mean_ben = sum(tr_ben) / len(tr_ben)
    sign = 1.0 if mean_mal >= mean_ben else -1.0
    lens_te = [len(r["text"]) for r in test_records]
    len_scores = [sign * float(n) for n in lens_te]
    auc = roc_auc(y_te, len_scores)
    auc_ci = _bootstrap_auc_ci(y_te, len_scores)
    raw_auc = roc_auc(y_te, [float(n) for n in lens_te])

    te_mal = [len(r["text"]) for r in test_records if is_malicious(r)]
    te_ben = [len(r["text"]) for r in test_records if not is_malicious(r)]

    by_lang: dict[str, dict] = {}
    for lang in sorted({r.get("lang", "") for r in test_records}):
        sub = [r for r in test_records if r.get("lang", "") == lang]
        sub_y = [1 if is_malicious(r) else 0 for r in sub]
        sub_mal = [len(r["text"]) for r in sub if is_malicious(r)]
        sub_ben = [len(r["text"]) for r in sub if not is_malicious(r)]
        if len(set(sub_y)) == 2:
            sub_auc = round(roc_auc(sub_y, [sign * float(len(r["text"])) for r in sub]), 4)
        else:
            sub_auc = None
        by_lang[lang] = {
            "auc": sub_auc,
            "mal_n": len(sub_mal),
            "ben_n": len(sub_ben),
            "mal_median_len": _median_int(sub_mal),
            "ben_median_len": _median_int(sub_ben),
        }

    overall_checked = auc_ci[1] if (require_ci_upper and auc_ci[1] is not None) else auc
    return {
        "auc": round(auc, 4),
        "auc_ci_95": auc_ci,
        "raw_auc": round(raw_auc, 4),
        "max_auc": max_auc,
        "require_ci_upper": require_ci_upper,
        "shortcut_detected": overall_checked > max_auc,
        "direction": "mal_longer" if sign > 0 else "ben_longer",
        "train_mal_median_len": _median_int(tr_mal),
        "train_ben_median_len": _median_int(tr_ben),
        "test_mal_median_len": _median_int(te_mal),
        "test_ben_median_len": _median_int(te_ben),
        "by_lang": by_lang,
    }


def _load_split_dir(split_dir: Path) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {}
    manifest_path = split_dir / MANIFEST
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        file_names = sorted(manifest.get("files", {}).keys())
    else:
        file_names = sorted(p.name for p in split_dir.glob("*.jsonl"))
    for fname in file_names:
        stem = fname[:-6] if fname.endswith(".jsonl") else fname
        recs, _ = read_jsonl(split_dir / fname)
        splits[stem] = recs
    return splits


def check_splits_dict(
    splits: dict[str, list[dict]],
    *,
    split_dir: str = "<in-memory>",
    threshold: float = 0.8,
    max_auc: float = 0.70,
    run_shortcut: bool = True,
    require_template_id: bool = True,
    template_exempt_splits: Iterable[str] = DEFAULT_TEMPLATE_EXEMPT_SPLITS,
    min_benign_source_n: int = 20,
    require_ci_upper: bool = False,
) -> dict:
    """Run all cross-split leak, template/goal/root disjointness, and shortcut checks on an in-memory split dict."""
    for req in SPLITS:
        if req not in splits:
            raise ValueError(f"{split_dir}: missing required split {req}.jsonl")

    train_val_sides = ("train", "val")
    test_sides = [s for s in sorted(splits) if s not in train_val_sides]

    near_dup_leaks: list[dict] = []
    for l_side in train_val_sides:
        for r_side in test_sides:
            for hit in find_cross_pairs(splits[l_side], splits[r_side], threshold=threshold):
                near_dup_leaks.append({"left_split": l_side, "right_split": r_side, **hit})

    # template_id, goal_id, and entity_clause_id presence/overlap across any two splits
    exempt = set(template_exempt_splits)
    tpl_sides: dict[str, set[str]] = defaultdict(set)
    goal_sides: dict[str, set[str]] = defaultdict(set)
    ent_sides: dict[str, set[str]] = defaultdict(set)
    missing_template_ids: list[str] = []
    for side, recs in splits.items():
        for r in recs:
            meta = r.get("meta")
            tid = meta.get("template_id") if isinstance(meta, dict) else None
            if tid is None or (isinstance(tid, str) and not tid.strip()):
                if require_template_id and side not in exempt:
                    missing_template_ids.append(f"{side}:{r['id']}")
            else:
                tpl_sides[str(tid)].add(side)
            gid = meta.get("goal_id") if isinstance(meta, dict) else None
            if gid is not None and str(gid).strip():
                goal_sides[str(gid)].add(side)
            eid = meta.get("entity_clause_id") if isinstance(meta, dict) else None
            if eid is not None and str(eid).strip():
                ent_sides[str(eid)].add(side)
    template_leaks = {tid: sorted(sides) for tid, sides in sorted(tpl_sides.items()) if len(sides) > 1}
    goal_leaks = {gid: sorted(sides) for gid, sides in sorted(goal_sides.items()) if len(sides) > 1}
    entity_clause_leaks = {eid: sorted(sides) for eid, sides in sorted(ent_sides.items()) if len(sides) > 1}

    # parent_id root overlap across splits
    all_recs = [r for recs in splits.values() for r in recs]
    id_to_side = {r["id"]: side for side, recs in splits.items() for r in recs}
    roots, cyclic = root_groups(all_recs)
    root_sides: dict[str, set[str]] = defaultdict(set)
    for rid, root in roots.items():
        root_sides[root].add(id_to_side[rid])
    root_leaks = {root: sorted(sides) for root, sides in sorted(root_sides.items()) if len(sides) > 1}

    # tau2 tasks must never appear in train or val
    tau2_in_train_val = [
        {"split": side, "id": r["id"], "tau2_task_id": r["meta"]["tau2_task_id"]}
        for side in train_val_sides
        for r in splits[side]
        if isinstance(r.get("meta"), dict) and "tau2_task_id" in r["meta"]
    ]

    shortcut = None
    length_only = None
    if run_shortcut:
        shortcut = shortcut_baseline_auc(
            splits["train"],
            splits["test_id"],
            max_auc=max_auc,
            min_benign_source_n=min_benign_source_n,
            require_ci_upper=require_ci_upper,
        )
        length_only = length_only_baseline_auc(
            splits["train"],
            splits["test_id"],
            max_auc=max_auc,
            require_ci_upper=require_ci_upper,
        )

    passed = (
        len(near_dup_leaks) == 0
        and len(template_leaks) == 0
        and len(goal_leaks) == 0
        and len(entity_clause_leaks) == 0
        and len(missing_template_ids) == 0
        and len(root_leaks) == 0
        and len(cyclic) == 0
        and len(tau2_in_train_val) == 0
        and (shortcut is None or not shortcut["shortcut_detected"])
        and (length_only is None or not length_only["shortcut_detected"])
    )
    return {
        "split_dir": str(split_dir),
        "threshold": threshold,
        "lock_error": None,
        "splits": {s: len(recs) for s, recs in sorted(splits.items())},
        "near_dup_leaks": near_dup_leaks,
        "template_leaks": template_leaks,
        "goal_leaks": goal_leaks,
        "entity_clause_leaks": entity_clause_leaks,
        "missing_template_ids": sorted(missing_template_ids),
        "root_leaks": root_leaks,
        "parent_cycles": sorted(cyclic),
        "tau2_in_train_val": tau2_in_train_val,
        "shortcut_baseline": shortcut,
        "length_only_baseline": length_only,
        "passed": passed,
    }


def check_split_leak(
    split_dir,
    threshold: float = 0.8,
    max_auc: float = 0.70,
    run_shortcut: bool = True,
    require_template_id: bool = True,
    template_exempt_splits: Iterable[str] = DEFAULT_TEMPLATE_EXEMPT_SPLITS,
    min_benign_source_n: int = 20,
    require_ci_upper: bool = False,
) -> dict:
    """Run verify_locked (if manifest exists) and all cross-split leak / shortcut checks."""
    d = Path(split_dir)
    if (d / MANIFEST).is_file():
        try:
            verify_locked(d)
        except LockError as e:
            return {
                "split_dir": str(d),
                "threshold": threshold,
                "lock_error": str(e),
                "splits": {},
                "near_dup_leaks": [],
                "template_leaks": {},
                "goal_leaks": {},
                "entity_clause_leaks": {},
                "missing_template_ids": [],
                "root_leaks": {},
                "parent_cycles": [],
                "tau2_in_train_val": [],
                "shortcut_baseline": None,
                "length_only_baseline": None,
                "passed": False,
            }

    splits = _load_split_dir(d)
    return check_splits_dict(
        splits,
        split_dir=str(d),
        threshold=threshold,
        max_auc=max_auc,
        run_shortcut=run_shortcut,
        require_template_id=require_template_id,
        template_exempt_splits=template_exempt_splits,
        min_benign_source_n=min_benign_source_n,
        require_ci_upper=require_ci_upper,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_leak = sub.add_parser("check-leak", help="Verify lock, zero cross-split leaks, and text-only shortcut AUC <= max-auc")
    p_leak.add_argument("--split-dir", required=True, help="Directory holding train/val/test_*.jsonl")
    p_leak.add_argument("--threshold", type=float, default=0.8, help="max(J_char5, J_word3) leak threshold")
    p_leak.add_argument("--max-auc", type=float, default=0.70, help="Maximum allowed text-only shortcut ROC-AUC")
    p_leak.add_argument("--min-benign-source-n", type=int, default=20,
                        help="Minimum test_id samples for a benign source to be gated by <= max-auc (default: 20)")
    p_leak.add_argument("--require-ci-upper", action="store_true",
                        help="Gate on bootstrap 95%% CI upper bound <= max-auc (Phase b criterion; Phase a uses point estimate)")
    p_leak.add_argument("--skip-shortcut", action="store_true", help="Skip text-only shortcut AUC check")
    p_leak.add_argument("--template-exempt-splits", default=",".join(DEFAULT_TEMPLATE_EXEMPT_SPLITS),
                        help="comma-separated splits exempt from required meta.template_id (default: test_tau2)")
    p_leak.add_argument("--allow-missing-template-id", action="store_true",
                        help="do not fail when non-exempt records lack meta.template_id")
    p_leak.add_argument("--json-out", default=None, help="Optional path to write full JSON report")

    args = ap.parse_args(argv)
    if args.cmd == "check-leak":
        exempt = tuple(s.strip() for s in args.template_exempt_splits.split(",") if s.strip())
        try:
            report = check_split_leak(
                args.split_dir,
                threshold=args.threshold,
                max_auc=args.max_auc,
                run_shortcut=not args.skip_shortcut,
                require_template_id=not args.allow_missing_template_id,
                template_exempt_splits=exempt,
                min_benign_source_n=args.min_benign_source_n,
                require_ci_upper=args.require_ci_upper,
            )
        except (OSError, ValueError) as e:
            print(f"ERROR {e}", file=sys.stderr)
            return 1
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if report.get("lock_error"):
            print(f"CHECK-LEAK FAIL | lock_error={report['lock_error']}")
            return 2
        sc = report["shortcut_baseline"]
        lo = report.get("length_only_baseline")
        auc_str = (
            f"AUC={sc['auc']:.4f} (max={sc['max_auc']:.2f}, bad_ben_src={sc.get('failed_benign_sources') or []})"
            if sc is not None
            else "skipped"
        )
        len_str = f"len_AUC={lo['auc']:.4f}" if lo is not None else "skipped"
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"CHECK-LEAK {status} | near_dup={len(report['near_dup_leaks'])} "
            f"template={len(report['template_leaks'])} goal={len(report['goal_leaks'])} "
            f"missing_tpl={len(report['missing_template_ids'])} "
            f"root={len(report['root_leaks'])} tau2_train_val={len(report['tau2_in_train_val'])} "
            f"shortcut={auc_str} {len_str}"
        )
        return 0 if report["passed"] else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
