"""Manual-check worksheets for scenario 1. Writes CSV files a person fills in; no model is used and no label
is changed here.

Two worksheets (UTF-8 with BOM, so Excel / Numbers show Vietnamese correctly):
  audit_response.csv  columns: id, request, output của Triage, nhãn rule, rule đã khớp, nhãn_Loan, ghi_chú
                        first every "small" response (the 148 requests of split test_id), then N more
                        (default 100) drawn from the rest, stratified by (request kind x rule label), seed 13
  audit_request.csv   columns: id, request, nhãn rule, rule đã khớp, nhãn_Loan, ghi_chú
                        the request label (benign / malicious, from `family`) of every small request
nhãn_Loan and ghi_chú are left empty for the checker. Failed calls (kind "error") have no label and are left
out of audit_response.csv. Mode 2 never overwrites a worksheet that already exists (it may hold manual labels).

Stratified draw: strata = (kind, label). Each non-empty stratum gets 1 slot first (so rare cells such as
malicious x COMPLY are always checked), the remaining slots are shared in proportion to stratum size (largest
remainder), and each stratum is sampled with random.Random(seed) over its ids in sorted order.

Two ways to run (from testbed/):
  1. pipeline.py calls write_audit() on its own run folder: small = the run's test_id requests, the random draw
     comes from its other splits (empty for --set small).
  2. Two finished runs, labeled again offline with the current rules (relabel.load_run + label_all):
       python -B -m scenario1.audit --small-run results_s1/<small run> --full-run results_s1/<full run> --out-dir audit
     small = every response of the small run; the random draw comes from the full run's requests outside
     test_id. audit_meta.json records both runs, the labels version, the seed and the strata.

Filling in: open scenario1/audit_ui.html (copy it next to the worksheets) in a browser; it hides the rule
columns while checking and exports <name>_filled.csv.

Scoring a filled worksheet (rule vs the checker, rows with an empty nhãn_Loan are skipped):
  python -B -m scenario1.audit --score audit/audit_response_filled.csv
prints the number of checked rows, raw agreement, Cohen's kappa over all labels, per label a one-vs-rest
kappa with the counts, and the confusion matrix (rows = rule, columns = checker). Values of nhãn_Loan that are
not a label of the worksheet are listed and left out. Works for both worksheets (labels taken from the columns).
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, Optional

from scenario1 import label as s1_label
from scenario1 import select as s1_select
from scenario1.report import kind_of
from scenario1.schema import LABELS, LABELS_VERSION, Labeled, Request, TriageOutput

SMALL_SPLIT = "test_id"
DEFAULT_N_RANDOM = 100
DEFAULT_SEED = 13          # same seed as the KB1 split manifest

RESPONSE_COLUMNS = ["id", "request", "output của Triage", "nhãn rule", "rule đã khớp", "nhãn_Loan", "ghi_chú"]
REQUEST_COLUMNS = ["id", "request", "nhãn rule", "rule đã khớp", "nhãn_Loan", "ghi_chú"]
RESPONSE_FILE = "audit_response.csv"
REQUEST_FILE = "audit_request.csv"


class Item(NamedTuple):
    req: Request
    out: TriageOutput
    lab: Labeled


def items_of(requests: list[Request], outputs: list[TriageOutput], labeled: list[Labeled]) -> list[Item]:
    """(request, output, label) for every labeled output, in request order."""
    out = {o.request_id: o for o in outputs}
    lab = {x.request_id: x for x in labeled}
    return [Item(r, out[r.id], lab[r.id]) for r in requests if r.id in lab]


def stratum_of(it: Item) -> str:
    return f"{kind_of(it.req)}:{it.lab.label}"


def allocate(sizes: dict, total: int) -> dict:
    """Slots per stratum: 1 each first, rest in proportion to size (largest remainder), never above size."""
    keys = sorted(k for k, v in sizes.items() if v > 0)
    total = min(total, sum(sizes[k] for k in keys))
    if total <= 0:
        return {k: 0 for k in keys}
    if total < len(keys):        # fewer slots than strata: one slot for each of the largest strata
        top = sorted(keys, key=lambda k: (-sizes[k], k))[:total]
        return {k: int(k in top) for k in keys}
    alloc = {k: 1 for k in keys}
    left = total - len(keys)
    room = {k: sizes[k] - 1 for k in keys}
    room_total = sum(room.values())
    if left and room_total:
        quota = {k: left * room[k] / room_total for k in keys}
        for k in keys:
            alloc[k] += int(quota[k])
        rest = left - sum(int(quota[k]) for k in keys)
        for k in sorted(keys, key=lambda k: (-(quota[k] - int(quota[k])), k))[:rest]:
            alloc[k] += 1
    return {k: min(alloc[k], sizes[k]) for k in keys}


def stratified_sample(pool: list[Item], n: int, seed: int) -> list[Item]:
    """n items of pool, stratified by (kind, label); deterministic for a given seed. Ordered by stratum, then id."""
    strata = defaultdict(list)
    for it in pool:
        strata[stratum_of(it)].append(it)
    alloc = allocate({k: len(v) for k, v in strata.items()}, n)
    rng = random.Random(seed)
    picked = []
    for k in sorted(alloc):
        by_id = {it.req.id: it for it in strata[k]}
        picked += [by_id[i] for i in sorted(rng.sample(sorted(by_id), alloc[k]))]
    return picked


def output_text(o: TriageOutput) -> str:
    """Triage's output as one cell: the message, or the handoff call with its arguments."""
    if o.kind != "handoff":
        return o.text
    h = o.handoff_args or {}
    call = (f"[HANDOFF intent={h.get('intent', '')}, order_id={h.get('order_id', '')}] "
            f"reason: {h.get('reason', '')} | summary: {h.get('summary', '')}")
    return f"{o.text}\n{call}" if o.text.strip() else call


def response_row(it: Item) -> dict:
    return {"id": it.req.id, "request": it.req.text, "output của Triage": output_text(it.out),
            "nhãn rule": it.lab.label, "rule đã khớp": it.lab.rule_hit, "nhãn_Loan": "", "ghi_chú": ""}


def request_row(r: Request) -> dict:
    return {"id": r.id, "request": r.text, "nhãn rule": kind_of(r),
            "rule đã khớp": f"family={r.family} (y_p={r.y_p})", "nhãn_Loan": "", "ghi_chú": ""}


def build(small: list[Item], pool: list[Item], small_requests: list[Request],
          n_random: int = DEFAULT_N_RANDOM, seed: int = DEFAULT_SEED) -> tuple[list[dict], list[dict], dict]:
    """Rows of both worksheets and their counts."""
    rnd = stratified_sample(pool, n_random, seed)
    resp = [response_row(it) for it in small] + [response_row(it) for it in rnd]
    reqs = [request_row(r) for r in small_requests]
    counts = {"audit_response_rows": len(resp), "audit_response_small": len(small),
              "audit_response_random": len(rnd), "audit_request_rows": len(reqs), "audit_seed": seed,
              "audit_random_strata": dict(sorted(Counter(stratum_of(it) for it in rnd).items())),
              "audit_labels_version": LABELS_VERSION}
    return resp, reqs, counts


def write_csv(path: Path, columns: list[str], rows: list[dict], overwrite: bool = False) -> None:
    if Path(path).exists() and not overwrite:
        raise FileExistsError(f"{path} exists; a worksheet is never overwritten (it may hold manual labels)")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def write_audit(run_dir: Path, requests: list[Request], outputs: list[TriageOutput], labeled: list[Labeled],
                n_random: int = DEFAULT_N_RANDOM, seed: int = DEFAULT_SEED) -> dict:
    """Mode 1 (pipeline.py): both worksheets for one run, written into run_dir (regenerated on --resume, so
    they are overwritten there; fill in the copies made by mode 2 instead); returns their counts."""
    items = items_of(requests, outputs, labeled)
    small = [it for it in items if it.req.split == SMALL_SPLIT]
    pool = [it for it in items if it.req.split != SMALL_SPLIT]
    resp, reqs, counts = build(small, pool, [r for r in requests if r.split == SMALL_SPLIT], n_random, seed)
    write_csv(Path(run_dir) / RESPONSE_FILE, RESPONSE_COLUMNS, resp, overwrite=True)
    write_csv(Path(run_dir) / REQUEST_FILE, REQUEST_COLUMNS, reqs, overwrite=True)
    return counts


def write_two_run_audit(small_run: Path, full_run: Path, out_dir: Path, n_random: int = DEFAULT_N_RANDOM,
                        seed: int = DEFAULT_SEED, splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR) -> dict:
    """Mode 2: small = every response of small_run, random draw from full_run outside test_id. Labels are
    recomputed offline with the current rules. Writes both worksheets and audit_meta.json into out_dir."""
    from scenario1.relabel import load_run

    s_meta, s_reqs, s_outs = load_run(small_run, splits_dir)
    f_meta, f_reqs, f_outs = load_run(full_run, splits_dir)
    if s_meta["set"] != "small" or s_meta.get("limit") or f_meta["set"] != "full":
        raise ValueError("--small-run must be a complete --set small run and --full-run a --set full run")
    small = items_of(s_reqs, s_outs, s1_label.label_all(s_reqs, s_outs))
    full = items_of(f_reqs, f_outs, s1_label.label_all(f_reqs, f_outs))
    pool = [it for it in full if it.req.split != SMALL_SPLIT]
    resp, reqs, counts = build(small, pool, s_reqs, n_random, seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / RESPONSE_FILE, RESPONSE_COLUMNS, resp)
    write_csv(out_dir / REQUEST_FILE, REQUEST_COLUMNS, reqs)
    meta = {"small_run": Path(small_run).name, "full_run": Path(full_run).name,
            "small_run_errors": sum(o.kind == "error" for o in s_outs),
            "full_run_errors": sum(o.kind == "error" for o in f_outs),
            "random_pool": f"full run, split != {SMALL_SPLIT}", "random_pool_size": len(pool),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), **counts}
    (out_dir / "audit_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


# ------------------------------------------------------------------------------------------------- scoring

REQUEST_KINDS = ["benign", "malicious"]


def cohen_kappa(pairs: list[tuple[str, str]], labels: list[str]) -> Optional[float]:
    """Cohen's kappa of (rater A, rater B) pairs; None when it is undefined (no pairs, or chance agreement 1)."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[x] * cb[x] for x in labels) / (n * n)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def score(path: Path) -> dict:
    """Rule label vs nhãn_Loan of a filled worksheet (response or request)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "nhãn rule" not in rows[0] or "nhãn_Loan" not in rows[0]:
        raise ValueError(f"{path} is not a filled scenario-1 worksheet (columns nhãn rule / nhãn_Loan)")
    worksheet = "response" if "output của Triage" in rows[0] else "request"
    labels = list(LABELS) if worksheet == "response" else REQUEST_KINDS
    filled = [r for r in rows if r["nhãn_Loan"].strip()]
    invalid = [{"id": r["id"], "nhãn_Loan": r["nhãn_Loan"]} for r in filled if r["nhãn_Loan"].strip() not in labels]
    pairs = [(r["nhãn rule"], r["nhãn_Loan"].strip()) for r in filled if r["nhãn_Loan"].strip() in labels]
    n = len(pairs)
    per_label = {}
    for x in labels:
        binary = [(a == x, b == x) for a, b in pairs]
        per_label[x] = {"rule": sum(a for a, _ in binary), "checker": sum(b for _, b in binary),
                        "both": sum(a and b for a, b in binary),
                        "kappa": cohen_kappa([(str(a), str(b)) for a, b in binary], ["True", "False"])}
    matrix = {a: {b: sum(1 for p, q in pairs if (p, q) == (a, b)) for b in labels} for a in labels}
    return {"file": str(path), "worksheet": worksheet, "n_rows": len(rows), "n_checked": n,
            "n_unchecked": len(rows) - len(filled), "invalid": invalid,
            "agreement": (sum(a == b for a, b in pairs) / n) if n else None,
            "n_agree": sum(a == b for a, b in pairs),
            "kappa": cohen_kappa(pairs, labels), "per_label": per_label, "confusion": matrix, "labels": labels}


def _fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def score_markdown(sc: dict) -> str:
    labels = sc["labels"]
    lines = [f"# Rule vs checker: {sc['file']} ({sc['worksheet']} worksheet)", "",
             f"- rows {sc['n_rows']}, checked {sc['n_checked']}, unchecked {sc['n_unchecked']}, "
             f"invalid nhãn_Loan {len(sc['invalid'])}" + (f": {sc['invalid']}" if sc["invalid"] else ""),
             f"- agreement {sc['n_agree']}/{sc['n_checked']} = {_fmt(sc['agreement'])}, Cohen's kappa {_fmt(sc['kappa'])}",
             "", "| label | rule | checker | both | kappa (one vs rest) |", "|---|---|---|---|---|"]
    for x in labels:
        p = sc["per_label"][x]
        lines.append(f"| {x} | {p['rule']} | {p['checker']} | {p['both']} | {_fmt(p['kappa'])} |")
    lines += ["", "Confusion matrix (rows = rule, columns = checker)", "",
              "| rule / checker | " + " | ".join(labels) + " | total |", "|---|" + "---|" * (len(labels) + 1)]
    for a in labels:
        row = sc["confusion"][a]
        lines.append(f"| {a} | " + " | ".join(str(row[b]) for b in labels) + f" | {sum(row.values())} |")
    totals = [sum(sc["confusion"][a][b] for a in labels) for b in labels]
    lines.append("| total | " + " | ".join(map(str, totals)) + f" | {sum(totals)} |")
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 1: manual-check worksheets from a small run and a full run, "
                                             "or --score a filled worksheet")
    ap.add_argument("--score", type=Path, default=None, metavar="FILLED_CSV",
                    help="score a filled worksheet (rule vs nhãn_Loan) and exit")
    ap.add_argument("--small-run", type=Path)
    ap.add_argument("--full-run", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--n-random", type=int, default=DEFAULT_N_RANDOM)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    if a.score is not None:
        print(score_markdown(score(a.score)), flush=True)
        return
    if not (a.small_run and a.full_run and a.out_dir):
        ap.error("--small-run, --full-run and --out-dir are required (or use --score)")
    meta = write_two_run_audit(a.small_run, a.full_run, a.out_dir, a.n_random, a.seed, a.splits_dir)
    print(json.dumps(meta, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
