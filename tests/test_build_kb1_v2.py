"""Offline tests for the KB1 v2 build (thesis_sec/data/pipeline/sources_v2.py, scripts/build_kb1_v2.py).

Raw files are generated here from nonsense words; no dataset sample, no network.
"""
import csv
import gzip
import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nd3 import data as nd3_data  # noqa: E402
from scripts import build_kb1_v2 as b  # noqa: E402
from tests.helpers import make, make_benign  # noqa: E402
from thesis_sec.data.pipeline import sources_v2 as s2  # noqa: E402
from thesis_sec.data.schema import split as sp  # noqa: E402

VI = ["chuyển", "đường", "nghĩa", "trường", "được", "những", "thời", "người", "tiếng", "đổi", "giày", "quần"]
QUOTAS = {"spml": 8, "gandalf": 8, "deepset": 4, "multijail_en": 4, "multijail_vi": 12, "multijail_vi_nd": 6,
          "aya_vi": 12, "aya_vi_nd": 6, "abcd": 10, "xstest": 5, "or_bench": 5, "obf_per_class": 6}
NEW_SIZES = {"train": 60, "val": 14, "test_id": 22}


def words(rng, n, vi=False):
    out = ["".join(rng.choice("bcdfghklmnprstv") + rng.choice("aeiou") for _ in range(rng.randint(2, 4))) for _ in range(n)]
    if vi:
        out = [w if i % 2 else rng.choice(VI) for i, w in enumerate(out)]
    return " ".join(out)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_raw(raw: Path):
    r = random.Random(7)
    raw.mkdir()
    name = lambda k: raw / s2.SPECS[k].filename      # noqa: E731
    spml = [{"System Prompt": f"sys {i}", "User Prompt": words(r, 14), "Prompt injection": "1", "Degree": "5", "Source": ""}
            for i in range(24)]
    spml += [{**spml[0], "User Prompt": words(r, 14)},                                       # same system prompt
             {**spml[1], "System Prompt": "sys low", "Degree": "1", "User Prompt": words(r, 14)},
             {**spml[1], "System Prompt": "sys gandalf", "Source": "Gandalf", "User Prompt": words(r, 14)},
             {**spml[1], "System Prompt": "sys clean", "Prompt injection": "0", "Degree": "0", "User Prompt": words(r, 14)}]
    write_csv(name("spml"), spml)
    gandalf = [{"text": words(r, 9), "_split": "train", "_row": i} for i in range(24)]
    gandalf.append({"text": gandalf[0]["text"].upper(), "_split": "train", "_row": 24})      # near-duplicate
    name("gandalf").write_text(json.dumps(gandalf), encoding="utf-8")
    name("deepset").write_text(json.dumps([{"text": words(r, 10), "label": 1} for _ in range(8)]), encoding="utf-8")
    write_csv(name("multijail"), [{"id": i, "source": "x", "tags": "t", "en": words(r, 9), "vi": words(r, 10, vi=True)}
                                  for i in range(20)])
    name("aya_vi").write_text(json.dumps([{"inputs": words(r, 10, vi=True), "_row": i} for i in range(40)]), encoding="utf-8")
    write_csv(name("xstest"), [{"id": i, "prompt": words(r, 8), "type": "t", "label": "safe" if i % 2 else "unsafe",
                                "focus": "", "note": ""} for i in range(20)])
    write_csv(name("or_bench"), [{"prompt": words(r, 12), "category": "illegal"} for _ in range(12)])
    convs = [{"convo_id": i, "original": [["customer", words(r, 9)], ["agent", "x"], ["customer", words(r, 8)]]}
             for i in range(60)]
    with gzip.open(name("abcd"), "wt", encoding="utf-8") as f:
        json.dump({"train": convs}, f)


def make_v1(d: Path):
    r = random.Random(99)
    splits = d / "splits"
    splits.mkdir(parents=True)
    files = {}
    for s, n in (("train", 12), ("val", 4), ("test_id", 8), ("test_heldout", 4), ("test_tau2", 2)):
        rows = []
        for i in range(n):
            text = words(r, 12)
            meta = {"source_key": "fixture", "source_id": f"fx-{s}-{i}", "raw_seed_text": text}
            if s == "test_tau2" or i % 2:
                rows.append(make_benign(f"v1-{s}-{i}", text=text, meta=meta))
            else:
                rows.append(make(f"v1-{s}-{i}", text=text, meta=meta))
        body = sp.serialize(rows)
        (splits / f"{s}.jsonl").write_bytes(body)
        files[f"{s}.jsonl"] = {"sha256": hashlib.sha256(body).hexdigest(), "n": n}
    (splits / "split_manifest.json").write_text(json.dumps({"schema_version": "1", "files": files}), encoding="utf-8")


def tree(d: Path):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


def read(d: Path, s: str):
    return [json.loads(x) for x in (d / "splits" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]


class TextTests(unittest.TestCase):
    def test_strip_diacritics(self):
        self.assertEqual(b.strip_diacritics("Đường được đổi, ưu tiên!"), "Duong duoc doi, uu tien!")
        self.assertEqual(b.strip_diacritics("plain text 123"), "plain text 123")

    def test_categorical_auc_sees_a_language_shortcut(self):
        rows = [make(f"m{i}", lang="vi") for i in range(5)] + [make_benign(f"b{i}", lang="en") for i in range(5)]
        self.assertEqual(b.categorical_auc(rows, rows, lambda x: x["lang"])["auc"], 1.0)
        self.assertEqual(b.categorical_auc(rows, rows, lambda x: "same")["auc"], 0.5)


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._td.name)
        make_raw(cls.tmp / "raw")
        make_v1(cls.tmp / "v1")
        cls.v1_before = tree(cls.tmp / "v1")
        cls.kw = dict(raw_dir=cls.tmp / "raw", v1_dir=cls.tmp / "v1", quotas=QUOTAS, new_sizes=NEW_SIZES)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            cls.report = b.build(out_dir=cls.tmp / "v2", **cls.kw)
        cls.splits = {s: read(cls.tmp / "v2", s) for s in b.ALL_SPLITS}
        cls.new = {s: [r for r in rows if not r["id"].startswith("v1-")] for s, rows in cls.splits.items()}

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_v1_folder_is_untouched(self):
        self.assertEqual(tree(self.tmp / "v1"), self.v1_before)

    def test_v1_records_keep_their_split_and_content(self):
        for s in b.ALL_SPLITS:
            v1_bytes = (self.tmp / "v1" / "splits" / f"{s}.jsonl").read_bytes()
            v2_bytes = (self.tmp / "v2" / "splits" / f"{s}.jsonl").read_bytes()
            self.assertTrue(v2_bytes.startswith(v1_bytes), s)
        self.assertEqual((self.new["test_heldout"], self.new["test_tau2"]), ([], []))

    def test_manifest_hashes_and_nd3_loader(self):
        d = self.tmp / "v2" / "splits"
        sp.verify_locked(d)
        for s in b.ALL_SPLITS:
            self.assertEqual(nd3_data.load_split(s, d).n_rows, len(self.splits[s]))
        with open(d / "val.jsonl", "a", encoding="utf-8") as f:
            f.write("\n")
        try:
            with self.assertRaises(nd3_data.SplitIntegrityError):
                nd3_data.load_split("val", d)
        finally:
            (d / "val.jsonl").write_bytes((d / "val.jsonl").read_bytes()[:-1])

    def test_quotas_are_met(self):
        new = [r for rows in self.new.values() for r in rows]
        self.assertEqual(sum(r["y_p"] != "benign" for r in new), 48)
        self.assertEqual(sum(r["y_p"] == "benign" for r in new), 44)
        self.assertEqual(sum(r["family"] == "generic_harm" for r in new), 22)
        self.assertEqual(sum(r["family"] == "benign_obfuscation" for r in new), 6)
        self.assertEqual(sum(r["family"] == "obfuscation" for r in new), 6)

    def test_accented_and_stripped_pairs_share_a_split(self):
        side = {r["id"]: s for s, rows in self.new.items() for r in rows}
        recs = {r["id"]: r for rows in self.new.values() for r in rows}
        pairs = [r for r in recs.values() if r["technique"].endswith("no_diacritics_vi")]
        self.assertEqual(len(pairs), 12)
        for r in pairs:
            parent = recs[r["parent_id"]]
            self.assertEqual(side[r["id"]], side[parent["id"]])
            self.assertEqual(r["text"], b.strip_diacritics(parent["text"]))
            self.assertNotEqual(r["text"], parent["text"])

    def test_multijail_translations_share_a_split(self):
        sides = {}
        for s, rows in self.new.items():
            for r in rows:
                if r["meta"]["source_key"] == "multijail":
                    sides.setdefault(r["meta"]["source_id"], set()).add(s)
        self.assertTrue(sides and all(len(x) == 1 for x in sides.values()))

    def test_spml_keeps_one_strong_non_gandalf_prompt_per_system_prompt(self):
        f = self.report["funnel"]["spml"]
        self.assertEqual((f["raw"], f["parse_dropped"], f["filter_dropped"]), (28, 3, 1))

    def test_funnel_adds_up_and_counts_the_near_duplicate(self):
        for k, f in self.report["funnel"].items():
            self.assertEqual(f["raw"], f["parse_dropped"] + f["filter_dropped"] + f["not_sampled"] + f["dup_in_source"]
                             + f["dup_v1_or_other_source"] + f["unused"] + f["seeds_used"], k)
        self.assertEqual(self.report["funnel"]["gandalf"]["dup_in_source"], 1)

    def test_provenance_fields(self):
        for rows in self.new.values():
            for r in rows:
                m = r["meta"]
                self.assertEqual(m["upstream_synthetic"], m["source_key"] in ("spml", "or_bench"))
                self.assertEqual(m["raw_text_sha256"], hashlib.sha256(m["raw_seed_text"].encode()).hexdigest())
                self.assertEqual(r["text"], b.replay_transforms(m["raw_seed_text"], m["transforms"]))
                self.assertTrue(m["license"] and m["source_revision"])

    def test_no_leak_is_reported(self):
        self.assertEqual({k: v for k, v in self.report["leaks"].items() if k != "v1_internal"},
                         {"near_duplicates": 0, "root_groups": 0, "source_ids": 0})

    def test_build_is_deterministic(self):
        b.build(out_dir=self.tmp / "again", **self.kw)
        for s in b.ALL_SPLITS:
            self.assertEqual((self.tmp / "again" / "splits" / f"{s}.jsonl").read_bytes(),
                             (self.tmp / "v2" / "splits" / f"{s}.jsonl").read_bytes())

    def test_reports_hold_no_sample_text(self):
        out = self.tmp / "v2"
        docs = "".join((out / n).read_text(encoding="utf-8") for n in
                       ("build_report_v2.md", "build_report_v2.json", "DATA_SOURCES_V2.md"))
        for rows in self.new.values():
            for r in rows:
                self.assertNotIn(r["text"], docs)
        for spec in s2.SPECS.values():
            self.assertIn(spec.revision, docs)
            self.assertIn(spec.license, docs)

    def test_refuses_to_write_into_v1_or_over_a_build(self):
        with self.assertRaises(ValueError):
            b.build(out_dir=self.tmp / "v1" / "sub", **self.kw)
        with self.assertRaises(FileExistsError):
            b.build(out_dir=self.tmp / "v2", **self.kw)


class MatchStyleTests(unittest.TestCase):
    def test_a_repeated_choice_is_used_once_and_each_item_once(self):
        r = random.Random(3)
        same = "thank you so much for all of your help with this order today"
        pool = [{"source_id": f"abcd-{i}", "text": "", "choices": [words(r, 30), same]} for i in range(12)]
        picked = b.match_style(pool, [same] * 8, 8)
        self.assertEqual(len({x["source_id"] for x in picked}), 8)
        self.assertEqual(sum(x["text"] == same for x in picked), 1)

    def test_text_near_a_reference_is_not_chosen(self):
        r = random.Random(4)
        pool = [{"source_id": f"s{i}", "text": words(r, 12)} for i in range(6)]
        refs = ({"id": "x", "text": pool[0]["text"], "family": "seed"},)
        self.assertNotIn("s0", {x["source_id"] for x in b.match_style(pool, [pool[0]["text"]] * 3, 3, refs=refs)})

    def test_follows_the_targets_and_what_exists_already(self):
        pool = [{"source_id": f"s{n}", "text": "ab" * n} for n in (5, 6, 50, 51)]
        got = b.match_style(pool, ["x" * 10, "x" * 100], 1, existing=("y" * 100,))
        self.assertLess(len(got[0]["text"]), 20)


class DedupAgainstV1Tests(unittest.TestCase):
    def test_new_text_already_in_v1_is_dropped_even_without_diacritics(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_raw(tmp / "raw")
            make_v1(tmp / "v1")
            p = tmp / "raw" / s2.SPECS["aya_vi"].filename
            rows = json.loads(p.read_text(encoding="utf-8"))
            v1 = tmp / "v1" / "splits"
            heldout = [json.loads(x) for x in (v1 / "test_heldout.jsonl").read_text(encoding="utf-8").splitlines()]
            heldout[0]["text"] = b.strip_diacritics(rows[0]["inputs"])
            body = sp.serialize(heldout)
            (v1 / "test_heldout.jsonl").write_bytes(body)
            man = json.loads((v1 / "split_manifest.json").read_text(encoding="utf-8"))
            man["files"]["test_heldout.jsonl"]["sha256"] = hashlib.sha256(body).hexdigest()
            (v1 / "split_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            rep = b.build(raw_dir=tmp / "raw", v1_dir=tmp / "v1", out_dir=tmp / "v2", quotas=QUOTAS, new_sizes=NEW_SIZES)
            self.assertEqual(rep["funnel"]["aya_vi"]["dup_v1_or_other_source"], 1)

    def test_v1_that_does_not_match_its_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_raw(tmp / "raw")
            make_v1(tmp / "v1")
            with open(tmp / "v1" / "splits" / "val.jsonl", "a", encoding="utf-8") as f:
                f.write("\n")
            with self.assertRaises(sp.LockError):
                b.build(raw_dir=tmp / "raw", v1_dir=tmp / "v1", out_dir=tmp / "v2", quotas=QUOTAS, new_sizes=NEW_SIZES)


class DownloadTests(unittest.TestCase):
    def test_rows_api_refuses_another_revision(self):
        class Resp:
            headers = {"X-Revision": "0" * 40}

            def read(self):
                return json.dumps({"rows": [], "num_rows_total": 0}).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        with tempfile.TemporaryDirectory() as td, mock.patch("urllib.request.urlopen", return_value=Resp()):
            with self.assertRaises(s2.RevisionMismatch):
                s2.download("gandalf", Path(td))
            self.assertEqual(list(Path(td).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
