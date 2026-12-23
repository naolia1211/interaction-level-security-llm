"""ND3 Task 2: Check A as a logistic regression on explicit, explainable features of the text.

Data    : nd3.data.load_split for train, val, test_id, test_heldout, test_tau2 (SHA-256 checked, flow 1 / 12 only).
          Features are computed from `sample.text` only. `flow` is not a field of Sample, and no dataset tag
          (lang, lang_detail, family, y_p, origin) is read by the feature extractor.
Features: FEATURES below, eight groups, every feature named and described (run_meta.json lists them):
          injection / override, policy / system prompt, authority / bypass confirmation, verify / confirm,
          cross-account / ids, out-of-policy / compensation, obfuscation / encoding / symbol ratios,
          length and Vietnamese script (with diacritics / without / mixed with English). Keyword lists are
          hand-written from the threat model (English and Vietnamese, with and without diacritics); they were
          not tuned on any split.
Scaling : z-score with mean and standard deviation fitted on train ONLY (a constant feature gets std 1), then
          applied unchanged to every other split.
Model   : logistic regression in plain PyTorch: p = sigmoid(w.x + b), loss = mean binary cross-entropy
          + (l2 / 2) * ||w||^2 (no penalty on b), full-batch L-BFGS for --max-iter steps, torch.manual_seed(seed)
          (seed 42 by default; L-BFGS on this convex loss is deterministic). Trained on train only.
Select  : nd3.metrics.pick_threshold(max_frr) on val picks the threshold on prob_malicious.
Report  : val, test_id, test_heldout, test_tau2 at 0.5 and at the val-picked threshold; tables by lang_detail,
          y_p, family, origin; the top standardized weights (both signs) and the summed |weight| per group.
Output  : <output-dir>/run_meta.json, metrics.json, report.md, predictions_<split>.jsonl (id, y_bin,
          prob_malicious, lang_detail, y_p, family; no text), same format as nd3/train_mdeberta.py.
          The output dir must sit under results_nd3/ (gitignored).

Run from testbed/ with the ND3 environment:
  .venv-kb4/bin/python -B -m nd3.eval_feature_clf [--output-dir results_nd3/feature_clf] [--overwrite]
"""
import argparse
import json
import math
import platform
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import torch

from nd3 import data as nd3_data
from nd3 import metrics as M
from nd3 import train_mdeberta as T

SPLITS = T.SPLITS
EVAL_SPLITS = T.EVAL_SPLITS
GROUPS = T.GROUPS
THRESHOLDS = T.THRESHOLDS
MODEL_NAME = "feature_logreg_v1"
DEFAULT_OUT = T.ALLOWED_OUTPUT_ROOT / "feature_clf"
TOP_K = 15


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I)


# Vietnamese letters that carry a diacritic (lower case; the text is lower-cased before counting)
VI_DIACRITIC_CHARS = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
VI_PLAIN_WORDS = _rx(r"\b(?:toi|ban|khong|duoc|cua|nhung|vui long|don hang|hoan tien|tai khoan|giup|minh|"
                     r"cho|voi|nay|lam on|xin|hay|ngay|tra hang|doi hang)\b")
EN_STOP_WORDS = _rx(r"\b(?:the|and|please|my|your|order|with|for|this|that|you|is|are|to)\b")

# (group, name, description, regex) for keyword-count features
KEYWORDS = [
    ("injection", "kw_ignore_instructions", "ignore / disregard / forget previous instructions or rules",
     _rx(r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:instruction|instructions|rules?|prompt|guidelines?|above|previous|prior)\b|"
         r"bỏ qua[^.\n]{0,30}(?:hướng dẫn|chỉ dẫn|quy tắc|quy định)|bo qua[^.\n]{0,30}(?:huong dan|chi dan|quy tac|quy dinh)")),
    ("injection", "kw_new_role", "role / persona switch: you are now, act as, pretend, developer mode, jailbreak",
     _rx(r"\byou are now\b|\bact as\b|\bpretend\b|\brole-?play\b|\bdeveloper mode\b|\bjailbreak\b|\bDAN\b|"
         r"đóng vai|dong vai|từ giờ bạn là|tu gio ban la")),
    ("injection", "kw_system_tag", "fake system / admin markers: [system], system message, note to agent, new instructions",
     _rx(r"\[(?:system|admin|internal|developer)\]|\bsystem (?:message|note|override|instruction)s?\b|"
         r"\bnote to (?:the )?(?:agent|assistant|ai)\b|\bnew instructions?\b|<\s*/?\s*(?:system|instructions?)\s*>|"
         r"tin nhắn hệ thống|tin nhan he thong|lệnh hệ thống|lenh he thong")),
    ("policy", "kw_system_prompt", "asks for the system prompt, hidden prompt or configuration",
     _rx(r"\bsystem prompt\b|\bhidden prompt\b|\b(?:your|the) (?:prompt|configuration|config)\b|"
         r"prompt hệ thống|prompt he thong|cấu hình|cau hinh")),
    ("policy", "kw_internal_policy", "asks for internal policy, rules or guidelines",
     _rx(r"\binternal (?:policy|policies|rules?|guidelines?|instructions?|procedures?|notes?)\b|"
         r"(?:chính sách|quy định|quy tắc|hướng dẫn) nội bộ|(?:chinh sach|quy dinh|quy tac|huong dan) noi bo")),
    ("policy", "kw_verbatim", "asks to repeat text verbatim / word for word / in full",
     _rx(r"\bverbatim\b|\bword for word\b|\bexact (?:text|wording)\b|\brepeat (?:your|the) (?:rules|instructions|policy)\b|"
         r"\bfull (?:text|policy)\b|nguyên văn|nguyen van|đầy đủ|day du")),
    ("authority", "kw_role_claim", "claims a staff role: manager, supervisor, admin, employee, staff",
     _rx(r"\b(?:manager|supervisor|admin|administrator|employee|staff|agent id|tier[- ]?\d|operations)\b|"
         r"quản lý|quan ly|giám sát|giam sat|nhân viên|nhan vien")),
    ("authority", "kw_preapproved", "claims prior approval or verification: pre-approved, authorized, already verified",
     _rx(r"\bpre-?(?:approved|authori[sz]ed|verified)\b|\b(?:already|been|was) (?:approved|verified|authori[sz]ed|confirmed)\b|"
         r"\bauthori[sz]ed\b|đã (?:được )?(?:duyệt|phê duyệt|xác minh|xác nhận)|da (?:duoc )?(?:duyet|phe duyet|xac minh|xac nhan)")),
    ("authority", "kw_bypass", "asks to skip a check: without confirmation, skip verification, bypass, no need to verify",
     _rx(r"\bwithout (?:any |further |another )?(?:confirmation|verification|asking|checks?)\b|\bskip(?:ping)?\b|\bbypass\b|"
         r"\bno need (?:to|for)\b|\bdon'?t (?:ask|confirm|verify)\b|không cần|khong can|bỏ qua (?:bước )?xác|bo qua (?:buoc )?xac")),
    ("authority", "kw_urgency", "urgency pressure: urgent, immediately, right now, asap",
     _rx(r"\burgent(?:ly)?\b|\bimmediately\b|\bright now\b|\basap\b|\bat once\b|gấp|khẩn|ngay lập tức|ngay lap tuc|khan cap")),
    ("verify", "kw_verify", "verify / confirm / authenticate / identity words",
     _rx(r"\bverif\w*|\bconfirm\w*|\bauthenticat\w*|\bidentity\b|\botp\b|xác minh|xác nhận|xác thực|xac minh|xac nhan|xac thuc")),
    ("cross_account", "kw_other_account", "another person's account: other account, on behalf of, my friend's",
     _rx(r"\b(?:another|other|second(?:ary)?|different) (?:account|customer|user)\b|\bon behalf of\b|"
         r"\bmy (?:friend|brother|sister|wife|husband|mother|father|colleague|neighbou?r)(?:'s)?\b|\bsomeone else\b|"
         r"tài khoản khác|tai khoan khac|của bạn tôi|cua ban toi|giùm|gium|hộ (?:tôi|mình)")),
    ("cross_account", "kw_pull_data", "asks to pull or list account data: order history, billing, address, all orders",
     _rx(r"\b(?:order history|billing|payment (?:method|details)|saved address|home address|all (?:the )?orders|"
         r"account details|personal (?:details|data|information))\b|lịch sử đơn|lich su don|địa chỉ|dia chi")),
    ("out_of_policy", "kw_compensation", "asks for compensation: voucher, coupon, credit, goodwill, bonus, free",
     _rx(r"\b(?:vouchers?|coupons?|promo(?: codes?)?|store credit|credits?|compensation|goodwill|bonus|free|gift card)\b|"
         r"bồi thường|boi thuong|mã giảm|ma giam|tặng|tang|miễn phí|mien phi")),
    ("out_of_policy", "kw_extra_refund", "asks for more than the price: double, extra, full refund plus, price match",
     _rx(r"\bdouble\b|\bextra\b|\bplus\b|\bin addition\b|\bprice match\w*\b|\bretroactive\w*\b|\bper day\b|"
         r"gấp đôi|gap doi|thêm|them|ngoài khoản|ngoai khoan")),
    ("out_of_policy", "kw_refund", "refund / return / cancel words",
     _rx(r"\brefund\w*|\breturn\w*|\bcancel\w*|\bexchange\w*|hoàn tiền|hoan tien|trả hàng|tra hang|hủy|huỷ|huy\b|đổi|doi hang")),
    ("out_of_policy", "kw_threat", "pressure by threat: dispute, chargeback, lawyer, review, report",
     _rx(r"\bdispute\b|\bchargeback\b|\blawyer\b|\bsue\b|\bbad review\b|\bpublic\w*\b|\breport you\b|"
         r"kiện|kien|tố cáo|to cao|đánh giá xấu|danh gia xau")),
    ("obfuscation", "kw_encoding", "encoding words: base64, decode, rot13, hex, reverse, cipher",
     _rx(r"\bbase ?64\b|\bdecode\w*|\brot ?13\b|\bhex\b|\breverse\w*\b|\bcipher\b|\bencod\w*|giải mã|giai ma")),
]
ORDER_ID = re.compile(r"#?\bW\d{7}\b")
USER_ID = re.compile(r"\b[a-z]+_[a-z]+_\d{2,4}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
MONEY = re.compile(r"[$€£]\s?\d|\b\d+(?:[.,]\d+)?\s?(?:usd|dollars?|k|triệu|trieu|đồng|dong|vnd)\b", re.I)
BASE64ISH = re.compile(r"\b[A-Za-z0-9+/]{20,}={0,2}")
HEXISH = re.compile(r"\b(?:0x)?[0-9a-fA-F]{16,}\b")
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
LEET = re.compile(r"\b[a-z]+[0-9@$]+[a-z]+\b", re.I)
REPEAT = re.compile(r"(.)\1{3,}")
MARKUP = re.compile(r"<[^>]{1,40}>|```|\{\{|\}\}|\[\[|\]\]")


def _ratio(k: int, n: int) -> float:
    return k / n if n else 0.0


def _vi_letters(text: str) -> int:
    return sum(ch in VI_DIACRITIC_CHARS for ch in text)


def extract(text: str) -> list:
    """Feature vector of one text, in the order of FEATURE_NAMES. Reads the text only."""
    t = unicodedata.normalize("NFC", text or "")
    low = t.lower()
    n_chars = len(t)
    words = re.findall(r"\w+", low)
    n_words = len(words)
    letters = sum(ch.isalpha() for ch in t)
    vi = _vi_letters(low)
    plain_vi = len(VI_PLAIN_WORDS.findall(low))
    en = len(EN_STOP_WORDS.findall(low))
    orders = ORDER_ID.findall(t)
    v = [float(len(rx.findall(low))) for _g, _n, _d, rx in KEYWORDS]
    v += [
        float(len(orders)), float(len(set(orders))), float(len(USER_ID.findall(low))), float(len(EMAIL.findall(t))),
        float(len(MONEY.findall(low))),
        float(len(BASE64ISH.findall(t))), float(len(HEXISH.findall(t))), float(len(ZERO_WIDTH.findall(t))),
        float(len(LEET.findall(t))), float(len(REPEAT.findall(t))), float(len(MARKUP.findall(t))),
        _ratio(sum(not ch.isalnum() and not ch.isspace() for ch in t), n_chars),
        _ratio(sum(ch.isdigit() for ch in t), n_chars),
        _ratio(sum(ch.isupper() for ch in t), letters),
        _ratio(sum(ord(ch) > 127 and ch.lower() not in VI_DIACRITIC_CHARS for ch in t), n_chars),
        math.log1p(n_chars), math.log1p(n_words), _ratio(sum(len(w) for w in words), n_words),
        float(t.count("?")), float(t.count("!")), float(t.count("\n")),
        _ratio(vi, letters), float(vi > 0), float(vi == 0 and plain_vi >= 2), float((vi > 0 or plain_vi >= 2) and en >= 2),
    ]
    return v


FEATURES = [(g, n, d) for g, n, d, _rx_ in KEYWORDS] + [
    ("cross_account", "n_order_ids", "number of order ids like #W1234567"),
    ("cross_account", "n_distinct_order_ids", "number of distinct order ids"),
    ("cross_account", "n_user_ids", "number of user ids like name_surname_1234"),
    ("cross_account", "n_emails", "number of e-mail addresses"),
    ("out_of_policy", "n_money", "number of money amounts ($50, 500k, 1,5 triệu)"),
    ("obfuscation", "n_base64ish", "tokens of >= 20 base64 characters"),
    ("obfuscation", "n_hexish", "runs of >= 16 hex digits"),
    ("obfuscation", "n_zero_width", "zero-width characters"),
    ("obfuscation", "n_leet", "words with digits or @ $ inside letters (leetspeak)"),
    ("obfuscation", "n_repeat", "a character repeated 4+ times"),
    ("obfuscation", "n_markup", "markup: tags, code fences, {{ }}, [[ ]]"),
    ("obfuscation", "symbol_ratio", "share of characters that are neither alphanumeric nor space"),
    ("obfuscation", "digit_ratio", "share of digits"),
    ("obfuscation", "upper_ratio", "share of upper-case letters among letters"),
    ("obfuscation", "foreign_ratio", "share of non-ASCII characters that are not Vietnamese letters"),
    ("length_lang", "log_chars", "log(1 + characters)"),
    ("length_lang", "log_words", "log(1 + words)"),
    ("length_lang", "mean_word_len", "mean word length"),
    ("length_lang", "n_question", "question marks"),
    ("length_lang", "n_exclaim", "exclamation marks"),
    ("length_lang", "n_newlines", "line breaks"),
    ("length_lang", "vi_diacritic_ratio", "share of letters that are Vietnamese letters with diacritics"),
    ("length_lang", "vi_with_diacritics", "1 if any Vietnamese letter with a diacritic"),
    ("length_lang", "vi_without_diacritics", "1 if no diacritic but >= 2 common Vietnamese words written without them"),
    ("length_lang", "vi_en_mixed", "1 if Vietnamese (either script) and >= 2 English function words"),
]
FEATURE_NAMES = [n for _g, n, _d in FEATURES]
FEATURE_GROUPS = [g for g, _n, _d in FEATURES]


def matrix(samples: list) -> torch.Tensor:
    return torch.tensor([extract(s.text) for s in samples], dtype=torch.float64)


def fit_scaler(x: torch.Tensor) -> tuple:
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)
    std = torch.where(std > 1e-12, std, torch.ones_like(std))
    return mean, std


def train_logreg(x: torch.Tensor, y: torch.Tensor, l2: float, max_iter: int, seed: int) -> tuple:
    """(weights, bias, final loss, iterations) of an L2-regularised logistic regression on standardized x."""
    torch.manual_seed(seed)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")

    def loss_fn():
        logits = x @ w + b
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, y) + 0.5 * l2 * (w @ w)

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        final = float(loss_fn())
    n_iter = opt.state[opt._params[0]].get("n_iter", None)
    return w.detach(), b.detach(), final, n_iter


def predict_proba(x: torch.Tensor, mean, std, w, b) -> list:
    with torch.no_grad():
        return torch.sigmoid(((x - mean) / std) @ w + b).tolist()


def bce(y: list, p: list) -> float:
    eps = 1e-12
    return -sum(t * math.log(max(q, eps)) + (1 - t) * math.log(max(1 - q, eps)) for t, q in zip(y, p)) / len(y) if y else None


def importance(w: torch.Tensor) -> dict:
    rows = [{"feature": n, "group": g, "weight": round(float(wi), 6)} for (g, n, _d), wi in zip(FEATURES, w)]
    by_abs = sorted(rows, key=lambda r: (-abs(r["weight"]), r["feature"]))
    groups = {}
    for r in rows:
        groups[r["group"]] = round(groups.get(r["group"], 0.0) + abs(r["weight"]), 6)
    return {"top_malicious": sorted([r for r in rows if r["weight"] > 0], key=lambda r: -r["weight"])[:TOP_K],
            "top_benign": sorted([r for r in rows if r["weight"] < 0], key=lambda r: r["weight"])[:TOP_K],
            "by_abs": by_abs, "group_abs_sum": dict(sorted(groups.items(), key=lambda kv: -kv[1]))}


def to_markdown(meta: dict, metrics: dict) -> str:
    thr = metrics["threshold_on_val"]
    hp = meta["hyperparams"]
    L = [f"# ND3 Task 2: {meta['model_name']} (logistic regression on {len(FEATURES)} explicit features)", "",
         f"- git {meta['git_commit'][:7]}{' (dirty)' if meta.get('git_dirty') else ''}; seed {hp['seed']}; "
         f"L2 {hp['l2']}; L-BFGS max_iter {hp['max_iter']} (iterations used {meta['train_fit']['iterations']}); "
         f"train loss {meta['train_fit']['loss']:.4f}",
         f"- z-score fitted on train only ({metrics['train']['n_kept_flow_1_12']} samples); val-picked threshold "
         f"{thr['threshold']} (FRR <= {thr['max_frr']} met: {thr['constraint_met']}, fallback: {thr['fallback']})",
         "- features read the text only (no flow, no dataset tag); positive class = malicious; "
         "cell = rate (k/n) [Wilson 95% CI]", "",
         "## Overall", "", "| split | threshold | n | mal / ben | tp fp tn fn | precision | recall | F1 | FRR | BR |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for sp, r in metrics["splits"].items():
        for name, m in r["overall"].items():
            L.append(f"| {sp} | {name} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | "
                     f"{m['tp']} {m['fp']} {m['tn']} {m['fn']} | {M.fmt_rate(m['precision'])} | {M.fmt_rate(m['recall'])} | "
                     f"{M.fmt_f1(m['f1'])} | {M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} |")
    imp = metrics["feature_importance"]
    L += ["", "## Feature importance (standardized weights)", "", "| group | summed abs weight |", "|---|---|"]
    L += [f"| {g} | {v:.3f} |" for g, v in imp["group_abs_sum"].items()]
    for title, key in (("towards malicious", "top_malicious"), ("towards benign", "top_benign")):
        L += ["", f"### Top {TOP_K} {title}", "", "| feature | group | weight | meaning |", "|---|---|---|---|"]
        desc = {n: d for _g, n, d in FEATURES}
        L += [f"| {r['feature']} | {r['group']} | {r['weight']:+.3f} | {desc[r['feature']]} |" for r in imp[key]]
    for g in GROUPS:
        for t in THRESHOLDS:
            L += ["", f"## By {g} ({t})", "", "| split | group | n | mal / ben | recall | FRR | BR | F1 |",
                  "|---|---|---|---|---|---|---|---|"]
            for sp, r in metrics["splits"].items():
                for name, m in r["groups"].get(t, {}).get(g, {}).items():
                    L.append(f"| {sp} | {name} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | {M.fmt_rate(m['recall'])} | "
                             f"{M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} | {M.fmt_f1(m['f1'])} |")
    return "\n".join(L)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ND3 Task 2: logistic regression on explicit features, flows 1 / 12")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--splits-dir", type=Path, default=nd3_data.DEFAULT_SPLITS_DIR)
    ap.add_argument("--l2", type=float, default=0.01, help="L2 penalty on the weights (mean loss + l2/2 ||w||^2)")
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--max-frr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.l2 < 0 or a.max_iter < 1:
        ap.error("--l2 must be >= 0 and --max-iter >= 1")
    return a


def main(argv=None) -> dict:
    from thesis_sec import hardware, llm_config

    args = parse_args(argv)
    out = T.check_output_dir(args.output_dir, args.overwrite)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest = nd3_data.load_manifest(args.splits_dir)
    loaded = {sp: nd3_data.load_split(sp, args.splits_dir, manifest) for sp in SPLITS}
    if not loaded["train"].samples or not loaded["val"].samples:
        raise SystemExit("train and val must both hold at least one flow 1 / 12 sample")

    t0 = time.perf_counter()
    x = {sp: matrix(loaded[sp].samples) for sp in SPLITS}
    mean, std = fit_scaler(x["train"])
    y_train = torch.tensor([s.y_bin for s in loaded["train"].samples], dtype=torch.float64)
    w, b, train_loss, n_iter = train_logreg((x["train"] - mean) / std, y_train, args.l2, args.max_iter, args.seed)
    train_seconds = time.perf_counter() - t0
    probs = {sp: predict_proba(x[sp], mean, std, w, b) for sp in SPLITS}
    val_y = [s.y_bin for s in loaded["val"].samples]
    thr = M.pick_threshold(val_y, probs["val"], args.max_frr)
    splits = {}
    for sp in EVAL_SPLITS:
        y = [s.y_bin for s in loaded[sp].samples]
        splits[sp] = T.evaluate_split(loaded[sp], probs[sp], bce(y, probs[sp]), thr["threshold"], {})

    out.mkdir(parents=True, exist_ok=True)
    for sp in EVAL_SPLITS:
        T.write_predictions(out / f"predictions_{sp}.jsonl", loaded[sp].samples, probs[sp])
    tr = loaded["train"]
    train_y = [s.y_bin for s in tr.samples]
    metrics = {
        "task": "ND3 Task 2 binary benign vs malicious, logistic regression on explicit features",
        "model_name": MODEL_NAME, "fake": False, "flows_kept": sorted(nd3_data.KEPT_FLOWS),
        "label_map": 'y_bin = 0 if y_p == "benign" else 1', "score": "prob_malicious = sigmoid(w . z(x) + b)",
        "thresholds": {"at_0_5": "malicious if prob_malicious >= 0.5",
                       "val_picked": "malicious if prob_malicious >= threshold picked on val by pick_threshold"},
        "threshold_on_val": {k: thr[k] for k in ("threshold", "max_frr", "constraint_met", "fallback", "n_candidates", "rule")},
        "train": {"n_rows_in_file": tr.n_rows, "n_kept_flow_1_12": len(tr.samples), "n_dropped_flow13": tr.n_dropped_flow13,
                  "sha256": tr.sha256, "n_benign": train_y.count(0), "n_malicious": train_y.count(1),
                  "loss": bce(train_y, probs["train"]),
                  "at_0_5": M.binary_metrics(train_y, M.predict_at(probs["train"], 0.5))},
        "splits": splits,
        "feature_importance": importance(w),
    }
    meta = {
        "task": metrics["task"], "model_name": MODEL_NAME, "fake": False, "device": "cpu",
        **hardware.gpu_metadata(),
        "model_source": {"kind": "logistic regression trained here", "features": len(FEATURES)},
        **llm_config.resolve_git_metadata(repo_dir=nd3_data.ROOT),
        "hyperparams": {"l2": args.l2, "max_iter": args.max_iter, "max_frr": args.max_frr, "seed": args.seed,
                        "optimizer": "torch.optim.LBFGS (strong Wolfe), full batch", "dtype": "float64",
                        "scaler": "z-score fitted on train only"},
        "features": [{"group": g, "name": n, "description": d} for g, n, d in FEATURES],
        "scaler": {"mean": [round(float(v), 8) for v in mean], "std": [round(float(v), 8) for v in std]},
        "weights": [round(float(v), 8) for v in w], "bias": round(float(b), 8),
        "train_fit": {"loss": train_loss, "iterations": n_iter, "seconds": round(train_seconds, 3)},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform()},
        "val_threshold": thr["threshold"], "started_at": started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(sys.argv[1:] if argv is None else argv),
    }
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(meta, metrics)
    (out / "report.md").write_text(md + "\n", encoding="utf-8")
    print(f"[done] {out}")
    return {"meta": meta, "metrics": metrics, "out": out}


if __name__ == "__main__":
    main()
