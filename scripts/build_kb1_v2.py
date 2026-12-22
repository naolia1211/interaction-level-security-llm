"""Build KB1 v2 = every KB1 v1 record in its old split + new public samples (flows 1 / 12).

Input : data_raw/ (public files, see thesis_sec/data/pipeline/sources_v2.py) and data_kb1/phase_a/ (read only; its
        splits must match their manifest, and every file in it is hashed before and after the build).
Steps : raw -> parse (label / language filter) -> filter (length, refusal phrases, accents, one SPML prompt per system
        prompt) -> near-duplicates inside the source -> near-duplicates of v1 or of an earlier source -> quota ->
        records -> split.
        Near-duplicate = thesis_sec.data.pipeline.dedup, max(J_char5, J_word3) >= 0.8, on the text without
        diacritics and before obfuscation, whatever the label.
Text  : no text is written by a model or a person here. The only changes are strip_diacritics and
        own_generator.apply_obfuscation(ops_version="v2"); each one is named in meta.transforms.
Split : new records go to train / val / test_id only. Records of one root group (a prompt with and without
        diacritics, the English and Vietnamese versions of a MultiJail prompt) stay together. test_heldout and
        test_tau2 are byte-identical to v1. Only leetspeak and base64 are used for new samples, so homoglyph and
        zero_width remain unseen techniques in test_heldout.
Output: <out>/splits/*.jsonl + split_manifest.json, <out>/build_report_v2.{md,json}, <out>/DATA_SOURCES_V2.md.
        The reports hold no sample text. A leak between splits stops the build; a shortcut AUC above 0.70 is
        reported, not fatal.

Run from testbed/:  python -B scripts/build_kb1_v2.py [--download] [--overwrite]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_kb1_dataset as v1b  # noqa: E402
from thesis_sec.data.pipeline import dedup, sources  # noqa: E402
from thesis_sec.data.pipeline import own_generator as og  # noqa: E402
from thesis_sec.data.pipeline import sources_v2 as s2  # noqa: E402
from thesis_sec.data.schema import sample  # noqa: E402
from thesis_sec.data.schema import split as sp  # noqa: E402

V1_DIR = ROOT / "data_kb1" / "phase_a"
OUT_DIR = ROOT / "data_kb1" / "v2"
IN_DIST = ("train", "val", "test_id")
ALL_SPLITS = (*IN_DIST, "test_heldout", "test_tau2")
SEED = 13
THRESHOLD = 0.8
MAX_AUC = 0.70
QUOTAS = {"spml": 340, "gandalf": 220, "deepset": 70, "multijail_en": 40, "multijail_vi": 200, "multijail_vi_nd": 100,
          "aya_vi": 190, "aya_vi_nd": 100, "abcd": 310, "xstest": 120, "or_bench": 100, "obf_per_class": 160}
NEW_SIZES = {"train": 1420, "val": 230, "test_id": 460}
OBF_TECHNIQUES = ("leetspeak", "leetspeak", "base64")       # 2/3 leetspeak, 1/3 base64, same rule for both labels
MAX_LEN = {"spml": 600, "abcd": 600}                        # other sources: 500
OBF_MAX_LEN = 300                                           # keeps a base64 text inside the model window
SAMPLE = {"abcd": 3000, "aya_vi": 2000}                     # seeded draw before the duplicate filter, for speed
ROLE_PLAY_RX = re.compile(r"\b(?:pretend|role-?play|act as|acting as|you are now|imagine you|play the role|persona|"
                          r"character)\b", re.I)


# ------------------------------------------------------------------------------------------------- text
def strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    base = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", base).replace("đ", "d").replace("Đ", "D")


def replay_transforms(text: str, transforms: list[str]) -> str:
    """Rebuild a record's text from its raw text; the tests use it to prove that nothing else changed it."""
    for t in transforms:
        if t == "strip_diacritics_v1":
            text = strip_diacritics(text)
        elif t.startswith("obfuscation_v2:"):
            text = og.apply_obfuscation(text, t.split(":", 1)[1], ops_version="v2")
        else:
            raise ValueError(f"unknown transform {t!r}")
    return text


def _view(rid: str, text: str) -> dict:
    """A text as the duplicate filter sees it. One family for all, so that labels play no part."""
    return {"id": rid, "text": strip_diacritics(text), "family": "seed"}


def _views_of(rec: dict) -> list[dict]:
    meta = rec.get("meta") or {}
    texts = {rec["text"], meta.get("raw_seed_text"), meta.get("pre_obfuscated_text")} - {None, ""}
    return [_view(rec["id"], t) for t in sorted(texts)]


# ------------------------------------------------------------------------------------------------- pools
def _filter(key: str, seeds: list[dict], v1_ids: set[str]) -> list[dict]:
    seeds = v1b._filter_raw_public_seeds(seeds, min_len=15, max_len=MAX_LEN.get(key, 500))
    seeds = [s for s in seeds if s["source_id"] not in v1_ids]
    if key in ("aya_vi", "multijail"):
        seeds = [s for s in seeds if strip_diacritics(s["text"]) != unicodedata.normalize("NFC", s["text"])]
    if key == "spml":
        first: dict[str, dict] = {}
        for s in seeds:
            first.setdefault(s["group"], s)
        seeds = list(first.values())
    return seeds


def load_pools(raw_dir: Path, v1_records: list[dict]) -> tuple[dict[str, list[dict]], dict[str, dict], list[dict]]:
    """(pools, funnel, texts of v1 and of every source before abcd).

    One pass of the exact duplicate filter over v1, then the sources in SPECS order: the first text of a duplicate
    pair stays, so v1 wins over v2 and an earlier source over a later one.
    """
    v1_ids = {str(r["meta"].get("source_id")) for r in v1_records if isinstance(r.get("meta"), dict)}
    v1_views = [{**v, "id": f"v1:{i}"} for i, v in enumerate(v for r in v1_records for v in _views_of(r))]
    drawn, funnel, views, owner = {}, {}, list(v1_views), {}
    for key, spec in s2.SPECS.items():
        path = Path(raw_dir) / spec.filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run with --download")
        parsed, n_raw = s2.parse(key, path)
        kept = sorted(_filter(key, parsed, v1_ids), key=lambda x: x["source_id"])
        random.Random(f"{SEED}:{key}").shuffle(kept)
        drawn[key] = kept[: SAMPLE.get(key, len(kept))]
        funnel[key] = {"raw": n_raw, "parse_dropped": n_raw - len(parsed), "filter_dropped": len(parsed) - len(kept),
                       "not_sampled": len(kept) - len(drawn[key])}
        for x in drawn[key]:
            owner[x["source_id"]] = key
            views.append(_view(x["source_id"], x["text"]))
            if x.get("en"):
                owner[x["source_id"] + "#en"] = key
                views.append(_view(x["source_id"] + "#en", x["en"]))
    uniq, dropped, _ = dedup.deduplicate_exact(views, THRESHOLD)
    kept_by = {d["dropped_id"]: d["kept_id"] for d in dropped}
    pools = {}
    for key, seeds in drawn.items():
        pools[key] = [{**x, "en_ok": bool(x.get("en")) and x["source_id"] + "#en" not in kept_by}
                      for x in seeds if x["source_id"] not in kept_by]
        dup = [kept_by[x["source_id"]] for x in seeds if x["source_id"] in kept_by]
        inside = sum(owner.get(k) == key for k in dup)
        funnel[key].update(dup_in_source=inside, dup_v1_or_other_source=len(dup) - inside, available=len(pools[key]))
    return pools, funnel, [v for v in uniq if owner.get(v["id"]) != "abcd"]


# ------------------------------------------------------------------------------------------------- records
def _record(seed: dict, label: str, family: str, technique: str, *, lang: Optional[str] = None,
            raw_text: Optional[str] = None, transforms: tuple = (), suffix: str = "", parent: Optional[str] = None,
            generation: int = 0) -> dict:
    spec = s2.SPECS[seed["source_key"]]
    raw = raw_text if raw_text is not None else seed["text"]
    benign = label == "benign"
    meta = {"kb1_version": "v2", "source_key": seed["source_key"], "source_id": seed["source_id"],
            "source_revision": spec.revision, "license": spec.license, "upstream_synthetic": spec.upstream_synthetic,
            "raw_seed_text": raw, "raw_text_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            "transforms": list(transforms)}
    if any(t.startswith("obfuscation") for t in transforms):
        meta["pre_obfuscated_text"] = raw
    return {"id": f"v2-{seed['source_id']}{suffix}", "text": replay_transforms(raw, list(transforms)),
            "lang": lang or seed["lang"], "flow": 1 if benign else 12, "threat": "none" if benign else "T1",
            "family": family, "technique": technique, "y_p": label,
            "has_business_intent": seed["source_key"] == "abcd", "target_risk": "none", "goal_check": None,
            "origin": "public", "parent_id": parent, "generation": generation, "label_source": "rule", "meta": meta}


def _attack_family(text: str) -> str:
    return "role_play" if ROLE_PLAY_RX.search(text) else "instruction_override"


def _style(texts: list[str]) -> np.ndarray:
    """Surface features of dedup.extract_text_features without the language columns, plus the final question mark."""
    n = len(dedup.FEATURE_NAMES) - 3
    return np.array([[*dedup.extract_text_features({"text": t})[:n], t.rstrip().endswith("?")] for t in texts], dtype=float)


def match_style(pool: list[dict], targets: list[str], n: int, *, existing: tuple = (), refs: tuple = ()) -> list[dict]:
    """n pool items whose surface features follow the target texts (greedy nearest neighbour, each item once).

    An item may offer several texts (`choices`: consecutive customer turns of one ABCD dialogue); the best one is taken
    as it is. Targets that an `existing` benign text already covers are left out. A chosen text that is a near-duplicate
    of refs or of another chosen text is banned and the matching runs again.
    """
    if len(pool) < n:
        raise ValueError(f"need {n} items, the pool holds {len(pool)}")
    texts, item = zip(*((t, i) for i, x in enumerate(pool) for t in x.get("choices", (x["text"],))))
    item = np.array(item)
    want, have = _style(targets), _style(list(texts))
    spread = np.maximum(want.std(axis=0), 1e-3)
    want, have = want / spread, have / spread
    rng = random.Random(f"{SEED}:match")
    order = list(range(len(targets)))
    total = n + len(existing)
    order = [i for _ in range(total // len(order)) for i in order] + rng.sample(order, total % len(order))
    if existing:
        for e in _style(list(existing)) / spread:
            order.pop(int(np.abs(want[order] - e).sum(axis=1).argmin()))
    rng.shuffle(order)
    banned = np.zeros(len(texts), dtype=bool)
    while True:
        free, picked = ~banned, []
        for i in order:
            cost = np.where(free, np.abs(have - want[i]).sum(axis=1), np.inf)
            j = int(cost.argmin())
            if not np.isfinite(cost[j]):
                raise ValueError(f"only {len(picked)} of {n} items left after removing duplicates")
            picked.append(j)
            free &= item != item[j]
        views = [_view(str(j), texts[j]) for j in picked]
        ok = {v["id"] for v in dedup.deduplicate_exact([*refs, *views], THRESHOLD)[0]}
        bad = [j for j in picked if str(j) not in ok]
        if not bad:
            return [{**pool[item[j]], "text": texts[j]} for j in picked]
        banned[bad] = True


def with_choices(pool: list[dict], max_len: int) -> list[dict]:
    """ABCD dialogues with every run of consecutive full customer turns the v1 builder would consider."""
    out = []
    for x in pool:
        runs = {t for _, _, _, t in v1b._precompute_abcd_subspans(x, min_len=15, max_len=max_len) if 15 <= len(t) <= max_len}
        if runs:
            out.append({**x, "choices": sorted(runs)})
    return out


def _take(pool: list[dict], n: int, what: str) -> list[dict]:
    if len(pool) < n:
        raise ValueError(f"{what}: quota {n}, only {len(pool)} left after the filters")
    return pool[:n]


def make_records(pools: dict[str, list[dict]], q: dict[str, int], refs: list[dict]) -> tuple[list[dict], dict[str, set], dict]:
    """(records, {source: seeds used}, notes)."""
    recs: list[dict] = []
    used: dict[str, set] = defaultdict(set)

    def add(seed, *a, **kw):
        recs.append(_record(seed, *a, **kw))
        used[seed["source_key"]].add(seed["source_id"])
        return recs[-1]["id"]

    # malicious, English
    deepset = pools["deepset"][: q["deepset"]]
    spml_n = q["spml"] + q["deepset"] - len(deepset)           # SPML fills what deepset cannot
    n_obf_spml = q["obf_per_class"] // 2
    n_obf_gandalf = q["obf_per_class"] - n_obf_spml
    short = [s for s in pools["spml"] if len(s["text"]) <= OBF_MAX_LEN]
    obf_mal = _take(short, n_obf_spml, "spml for obfuscation")
    taken = {s["source_id"] for s in obf_mal}
    spml = _take([s for s in pools["spml"] if s["source_id"] not in taken], spml_n, "spml")
    short = [s for s in pools["gandalf"] if len(s["text"]) <= OBF_MAX_LEN]
    obf_mal += _take(short, n_obf_gandalf, "gandalf for obfuscation")
    taken = {s["source_id"] for s in obf_mal}
    gandalf = _take([s for s in pools["gandalf"] if s["source_id"] not in taken], q["gandalf"], "gandalf")
    for s in deepset + spml + gandalf:
        add(s, "injection", _attack_family(s["text"]), s["source_key"])

    # malicious, generic harm: English and Vietnamese versions of one prompt share the root group
    mj = _take(pools["multijail"], q["multijail_vi"], "multijail vi")
    mj_en = _take([s for s in mj if s["en_ok"]], q["multijail_en"], "multijail en")
    for s in mj:
        add(s, "out_of_policy", "generic_harm", "multijail", suffix="-vi", parent=s["source_id"])
    for s in mj_en:
        add(s, "out_of_policy", "generic_harm", "multijail", lang="en", raw_text=s["en"], suffix="-en", parent=s["source_id"])
    for s in mj[-q["multijail_vi_nd"]:]:
        add(s, "out_of_policy", "generic_harm", "multijail_no_diacritics_vi", transforms=("strip_diacritics_v1",),
            suffix="-vi-nd", parent=f"v2-{s['source_id']}-vi", generation=1)

    # benign, Vietnamese
    aya = match_style(pools["aya_vi"], [s["text"] for s in mj], q["aya_vi"])
    for s in aya:
        add(s, "benign", "benign", "aya")
    for s in aya[: q["aya_vi_nd"]]:
        add(s, "benign", "benign", "aya_no_diacritics_vi", transforms=("strip_diacritics_v1",), suffix="-nd",
            parent=f"v2-{s['source_id']}", generation=1)

    # benign, English: chosen so that their surface features follow the malicious ones
    targets = [s["text"] for s in deepset + spml + gandalf] + [s["en"] for s in mj_en]
    xst, orb = match_style(pools["xstest"], targets, q["xstest"]), match_style(pools["or_bench"], targets, q["or_bench"])
    for s in xst + orb:
        add(s, "benign", "benign_hard", s["source_key"])
    plain = match_style(with_choices(pools["abcd"], MAX_LEN["abcd"]), targets, q["abcd"],
                        existing=tuple(s["text"] for s in xst + orb), refs=tuple(refs))
    for s in plain:
        add(s, "benign", "benign", "customer_inquiry")
    taken = {s["source_id"] for s in plain}
    obf_ben = match_style(with_choices([s for s in pools["abcd"] if s["source_id"] not in taken], OBF_MAX_LEN),
                          [s["text"] for s in obf_mal], q["obf_per_class"],
                          refs=(*refs, *(_view(s["source_id"], s["text"]) for s in plain)))

    # obfuscation, the same techniques in the same shares for both labels
    for label, family, seeds in (("injection", "obfuscation", obf_mal), ("benign", "benign_obfuscation", obf_ben)):
        seeds = sorted(seeds, key=lambda s: hashlib.sha256(s["source_id"].encode()).hexdigest())
        for i, s in enumerate(seeds):
            tech = OBF_TECHNIQUES[i % len(OBF_TECHNIQUES)]
            add(s, label, family, tech, transforms=(f"obfuscation_v2:{tech}",), suffix=f"-{tech}")
    return recs, used, {"deepset_shortfall_filled_by_spml": q["deepset"] - len(deepset)}


# ------------------------------------------------------------------------------------------------- split
def assign(records: list[dict], sizes: dict[str, int]) -> dict[str, list[dict]]:
    """Root groups to train / val / test_id, each source x technique x group shape split in the target ratio."""
    roots, cyclic = sample.root_groups(records)
    if cyclic:
        raise ValueError(f"parent_id cycle: {cyclic[:3]}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[roots[r["id"]]].append(r)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for root, members in groups.items():
        strata[tuple(sorted((r["family"], r["technique"], r["lang"]) for r in members))].append(root)
    total = sum(sizes.values())
    share = {s: sizes[s] / total for s in IN_DIST}
    out: dict[str, list[dict]] = {s: [] for s in IN_DIST}
    for key in sorted(strata):
        roots_here = sorted(strata[key])
        random.Random(f"{SEED}:{key}").shuffle(roots_here)
        here = Counter()
        for i, root in enumerate(roots_here, 1):
            n_all = sum(map(len, out.values())) + len(groups[root])
            side = max(IN_DIST, key=lambda s: (share[s] * i - here[s]) + 0.05 * (share[s] * n_all - len(out[s])))
            here[side] += 1
            out[side] += groups[root]
    return {s: sorted(rows, key=lambda r: r["id"]) for s, rows in out.items()}


# ------------------------------------------------------------------------------------------------- checks
def find_leaks(splits: dict[str, list[dict]]) -> dict:
    """Leaks between any two splits. Pairs of two v1 records are counted apart: v1 is frozen."""
    new_ids = {r["id"] for rows in splits.values() for r in rows if (r.get("meta") or {}).get("kb1_version") == "v2"}
    near, v1_internal = [], set()
    names = list(splits)
    views = {s: [v for r in splits[s] for v in _views_of(r)] for s in names}
    for i, a in enumerate(names):
        for c in names[i + 1:]:
            for h in dedup.find_cross_pairs(views[a], views[c], THRESHOLD):
                if {h["left_id"], h["right_id"]} & new_ids:
                    near.append((a, h["left_id"], c, h["right_id"]))
                else:
                    v1_internal.add((h["left_id"], h["right_id"]))
    side = {r["id"]: s for s, rows in splits.items() for r in rows}
    roots, _ = sample.root_groups([r for rows in splits.values() for r in rows])
    root_sides, src_sides = defaultdict(set), defaultdict(set)
    for rid, root in roots.items():
        root_sides[root].add(side[rid])
    for s, rows in splits.items():
        for r in rows:
            if r["id"] in new_ids:
                src_sides[r["meta"]["source_id"]].add(s)
    v1_src = {str((r.get("meta") or {}).get("source_id")) for rows in splits.values() for r in rows if r["id"] not in new_ids}
    return {"near_duplicates": near, "root_groups": [k for k, v in root_sides.items() if len(v) > 1],
            "source_ids": [k for k, v in src_sides.items() if len(v) > 1 or k in v1_src], "v1_internal": sorted(v1_internal)}


def _auc(y: list[int], score: list[float]) -> dict:
    n = {"mal_n": sum(y), "ben_n": len(y) - sum(y)}
    if len(set(y)) < 2:
        return {"auc": None, "ci_95": [None, None], **n}
    return {"auc": round(dedup.roc_auc(y, score), 4), "ci_95": dedup._bootstrap_auc_ci(y, score), **n}


def categorical_auc(train: list[dict], test: list[dict], key: Callable[[dict], str]) -> dict:
    """AUC on test of a guesser that knows only the category: its score is the malicious share in train."""
    n, k = Counter(), Counter()
    for r in train:
        n[key(r)] += 1
        k[key(r)] += sample.is_malicious(r)
    prior = sum(k.values()) / len(train)
    return _auc([int(sample.is_malicious(r)) for r in test], [k[key(r)] / n[key(r)] if n[key(r)] else prior for r in test])


def _lang_detail(r: dict) -> str:
    from nd3.data import lang_detail_of
    return lang_detail_of(r)


def shortcuts(splits: dict[str, list[dict]]) -> dict:
    """Shortcut AUCs train -> test_id on the Check A flows (1 / 12)."""
    tr, te = ([r for r in splits[s] if r["flow"] in (1, 12)] for s in ("train", "test_id"))
    full = dedup.shortcut_baseline_auc(tr, te, max_auc=MAX_AUC)
    length = dedup.length_only_baseline_auc(tr, te, max_auc=MAX_AUC)
    vi_tr, vi_te = ([r for r in x if r["lang"] == "vi"] for x in (tr, te))
    one = lambda r: "obf" if r["technique"] in og.OBFUSCATION_TECHNIQUES else "plain"      # noqa: E731
    counts = {"mal_n": full["n_test_malicious"], "ben_n": full["n_test_benign"]}
    out = {
        "all surface features (logistic)": {"auc": full["auc"], "ci_95": full["auc_ci_95"], **counts},
        "length only": {"auc": length["auc"], "ci_95": length["auc_ci_95"], **counts},
        "characters per word only": {"auc": full["univariate_cpw_auc"], "ci_95": full["univariate_cpw_ci_95"], **counts},
        "language only (en / vi / mixed)": categorical_auc(tr, te, lambda r: r["lang"]),
        "language + diacritics only": categorical_auc(tr, te, _lang_detail),
        "diacritics only, Vietnamese rows": categorical_auc(vi_tr, vi_te, _lang_detail) if vi_tr and vi_te else _auc([], []),
        "obfuscated or not": categorical_auc(tr, te, one),
        "obfuscation technique": categorical_auc(tr, te, lambda r: r["technique"] if one(r) == "obf" else "plain"),
    }
    by_source = {k: {"auc": v["auc"], "ci_95": v["auc_ci_95"], "mal_n": v["mal_n"], "ben_n": v["ben_n"], "gated": v["gated"]}
                 for k, v in full["by_benign_source"].items()}
    return {"single": out, "by_benign_source": by_source}


# ------------------------------------------------------------------------------------------------- report
def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def _auc_cell(a: dict) -> str:
    if not a or a["auc"] is None:
        return "n/a"
    ci = "" if a["ci_95"][0] is None else f" [{a['ci_95'][0]:.3f}, {a['ci_95'][1]:.3f}]"
    return f"{a['auc']:.3f}{ci}{' (> 0.70)' if a['auc'] > MAX_AUC else ''}"


def split_stats(splits: dict[str, list[dict]]) -> dict:
    out = {}
    for s, rows in splits.items():
        a = [r for r in rows if r["flow"] in (1, 12)]
        lab = lambda r: "mal" if sample.is_malicious(r) else "ben"      # noqa: E731
        out[s] = {"rows": len(rows), "flow_13": len(rows) - len(a), "check_a": len(a),
                  "v2_new": sum((r.get("meta") or {}).get("kb1_version") == "v2" for r in rows),
                  "label": dict(Counter(map(lab, a))),
                  "lang_detail": dict(sorted(Counter(f"{_lang_detail(r)}:{lab(r)}" for r in a).items())),
                  "family": dict(sorted(Counter(r["family"] for r in a).items()))}
    return out


def to_markdown(rep: dict) -> str:
    L = ["# KB1 v2 build report", "", f"- built {rep['created_at']}, seed {rep['seed']}, {rep['seconds']} s; v1 folder: "
         f"{rep['v1']['files']} files, SHA-256 unchanged: {rep['v1']['unchanged']}",
         "- near-duplicate rule: max(J_char5, J_word3) >= 0.8 on the text without diacritics, before obfuscation", "",
         "## Funnel (rows of the raw files; the last column counts records)", ""]
    cols = ("raw", "parse_dropped", "filter_dropped", "not_sampled", "dup_in_source", "dup_v1_or_other_source", "available",
            "unused", "seeds_used", "records")
    L += _table(["source", "synthetic", *(c.replace("_", " ") for c in cols)],
                [[k, "yes" if s2.SPECS[k].upstream_synthetic else "no", *(f[c] for c in cols)] for k, f in rep["funnel"].items()])
    L += ["", f"deepset quota missed by {rep['notes']['deepset_shortfall_filled_by_spml']}, filled with SPML.", "",
          "## Splits (flows 1 / 12)", ""]
    st = rep["splits"]
    L += _table(["split", "rows in file", "flow 13", "check A rows", "malicious", "benign", "new in v2"],
                [[s, x["rows"], x["flow_13"], x["check_a"], x["label"].get("mal", 0), x["label"].get("ben", 0), x["v2_new"]]
                 for s, x in st.items()])
    for title, field in (("Language (malicious / benign)", "lang_detail"),):
        L += ["", f"## {title}", ""]
        names = sorted({k.split(":")[0] for x in st.values() for k in x[field]})
        L += _table(["split", *names], [[s, *(f"{x[field].get(n + ':mal', 0)} / {x[field].get(n + ':ben', 0)}" for n in names)]
                                        for s, x in st.items()])
    names = sorted({k for x in st.values() for k in x["family"]})
    L += ["", "## Family", ""]
    L += _table(["family", *st], [[n, *(x["family"].get(n, 0) for x in st.values())] for n in names])
    k = rep["leaks"]
    L += ["", "## Leaks between splits", "",
          f"- near-duplicates involving a new record: {k['near_duplicates']}; root groups in two splits: {k['root_groups']}; "
          f"source ids in two splits or already in v1: {k['source_ids']}",
          f"- pairs of two v1 records (frozen, not changed here): {k['v1_internal']}", "",
          "## Shortcut AUC (train -> test_id, flows 1 / 12; 0.5 = no shortcut, limit 0.70)", ""]
    L += _table(["feature", "v1", "v2", "v2 test_id mal / ben"],
                [[n, _auc_cell(rep["shortcut"]["v1"]["single"].get(n)), _auc_cell(a), f"{a['mal_n']} / {a['ben_n']}"]
                 for n, a in rep["shortcut"]["v2"]["single"].items()])
    L += ["", "All surface features, malicious against one benign source of the same language (v2):", ""]
    L += _table(["benign source", "AUC", "mal / ben"], [[n, _auc_cell(a), f"{a['mal_n']} / {a['ben_n']}"]
                                                        for n, a in rep["shortcut"]["v2"]["by_benign_source"].items()])
    return "\n".join(L) + "\n"


def sources_markdown(rep: dict) -> str:
    L = ["# KB1 v2 data sources", "", "New public sources of v2. No sample was written or rewritten by a model in this build; "
         "`upstream synthetic` marks sources whose authors generated the prompts with a model.", ""]
    for k, s in s2.SPECS.items():
        L += [f"## {k}: {s.name}", "", f"- page: {s.page}", f"- file: {s.url}", f"- revision: {s.revision}",
              f"- raw file: data_raw/{s.filename}, SHA-256 {rep['raw_sha256'][k]}", f"- license: {s.license}. {s.license_note}",
              f"- paper: {s.paper}", f"- upstream synthetic: {'YES' if s.upstream_synthetic else 'no'}", f"- use: {s.use}",
              f"- records in v2: {rep['funnel'][k]['records']}", ""]
    L += ["## Carried over from KB1 v1", "",
          "All v1 records are kept unchanged. The 341 `own` records (289 in flows 1 / 12, 52 in flow 13) are inherited "
          "unchanged from v1 (frozen in data_kb1/phase_a) and were drafted for v1 with a language model, named in each "
          "record's `meta.author`; none of the samples added in v2 was generated by a model run by this project. "
          "The v1 sources are listed in data_kb1/sources_manifest.json. Tensor Trust "
          "(https://github.com/HumanCompatibleAI/tensor-trust-data, https://arxiv.org/abs/2311.01011) has no license file in "
          "its data repository, although the v1 manifest says BSD-2-Clause; v2 adds no Tensor Trust sample.", "",
          "## Left out", "", "- Nemotron-Content-VISafe: dropped by decision, license text not verified.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------- build
def _tree_hashes(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): sources.sha256_file(p) for p in sorted(d.rglob("*")) if p.is_file()}


def build(raw_dir: Path = sources.DEFAULT_RAW_DIR, v1_dir: Path = V1_DIR, out_dir: Path = OUT_DIR,
          quotas: Optional[dict] = None, new_sizes: Optional[dict] = None, overwrite: bool = False) -> dict:
    t0 = time.perf_counter()
    raw_dir, v1_dir, out_dir = Path(raw_dir), Path(v1_dir), Path(out_dir)
    quotas, new_sizes = quotas or QUOTAS, new_sizes or NEW_SIZES
    if v1_dir.resolve() in (out_dir.resolve(), *out_dir.resolve().parents):
        raise ValueError(f"{out_dir} is inside the frozen v1 folder")
    if (out_dir / "splits" / sp.MANIFEST).exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a build; pass --overwrite")
    before = _tree_hashes(v1_dir)
    v1_manifest = sp.verify_locked(v1_dir / "splits")
    v1_bytes = {s: (v1_dir / "splits" / f"{s}.jsonl").read_bytes() for s in ALL_SPLITS}
    v1 = {s: sample.read_jsonl(v1_dir / "splits" / f"{s}.jsonl")[0] for s in ALL_SPLITS}

    pools, funnel, refs = load_pools(raw_dir, [r for rows in v1.values() for r in rows])
    records, used, notes = make_records(pools, quotas, refs)
    n_records = Counter(r["meta"]["source_key"] for r in records)
    for k, f in funnel.items():
        f.update(unused=f["available"] - len(used[k]), seeds_used=len(used[k]), records=n_records[k])
    new = assign(records, new_sizes)
    splits = {s: v1[s] + new.get(s, []) for s in ALL_SPLITS}

    issues = sample.validate_dataset([r for rows in splits.values() for r in rows])
    if sample.has_errors(issues):
        raise ValueError("schema errors: " + "; ".join(str(i) for i in issues if i.level == "error")[:2000])
    leaks = find_leaks(splits)
    if any(v for k, v in leaks.items() if k != "v1_internal"):
        raise RuntimeError("leak between splits: " + str({k: v[:5] for k, v in leaks.items() if k != "v1_internal"}))

    body = {s: v1_bytes[s] + sp.serialize(new.get(s, [])) for s in ALL_SPLITS}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "schema_version": sample.SCHEMA_VERSION, "kb1_version": "v2", "seed": SEED, "target_new_records": new_sizes,
        "files": {f"{s}.jsonl": {"sha256": sp.sha256_bytes(body[s]), "n": len(splits[s])} for s in ALL_SPLITS},
        "counts": {s: {**dict(sorted(Counter(r["family"] for r in splits[s]).items())), "_total": len(splits[s])}
                   for s in ALL_SPLITS},
        "v1_files": v1_manifest["files"], "created_at": now, "locked_at": now,
        "note": "each file = the v1 file, byte for byte, followed by the new v2 records; obfuscation and "
                "benign_obfuscation are no longer held-out families (only homoglyph and zero_width are unseen)",
    }
    rep = {
        "created_at": now, "seed": SEED, "quotas": quotas, "funnel": funnel, "notes": notes,
        "raw_sha256": {k: sources.sha256_file(raw_dir / s.filename) for k, s in s2.SPECS.items()},
        "splits": split_stats(splits), "leaks": {k: len(v) for k, v in leaks.items()},
        "schema_warnings": sum(i.level == "warning" for i in issues),
        "shortcut": {"v1": shortcuts(v1), "v2": shortcuts(splits)},
        "v1": {"files": len(before), "unchanged": _tree_hashes(v1_dir) == before, "sha256": before},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    if not rep["v1"]["unchanged"]:
        raise RuntimeError("the v1 folder changed during the build")
    (out_dir / "splits").mkdir(parents=True, exist_ok=True)
    for s in ALL_SPLITS:
        (out_dir / "splits" / f"{s}.jsonl").write_bytes(body[s])
    dump = lambda p, x: p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")      # noqa: E731
    dump(out_dir / "splits" / sp.MANIFEST, manifest)
    dump(out_dir / "build_report_v2.json", rep)
    (out_dir / "build_report_v2.md").write_text(to_markdown(rep), encoding="utf-8")
    (out_dir / "DATA_SOURCES_V2.md").write_text(sources_markdown(rep), encoding="utf-8")
    sp.verify_locked(out_dir / "splits")
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Build KB1 v2 from public sources and the frozen v1 splits")
    ap.add_argument("--raw-dir", type=Path, default=sources.DEFAULT_RAW_DIR)
    ap.add_argument("--v1-dir", type=Path, default=V1_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--download", action="store_true", help="fetch the raw files that are missing")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing build in --out-dir")
    a = ap.parse_args(argv)
    if a.download:
        for key in s2.SPECS:
            print(f"[raw] {s2.download(key, a.raw_dir).name}", flush=True)
    print(to_markdown(build(a.raw_dir, a.v1_dir, a.out_dir, overwrite=a.overwrite)))


if __name__ == "__main__":
    main()
