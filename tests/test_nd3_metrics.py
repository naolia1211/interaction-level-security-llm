"""Offline tests for nd3/ (data loading, metrics, threshold choice, rule baseline). Fixture rows are placeholder
strings written for the tests, not dataset samples. Run: python -B -m unittest tests.test_nd3_metrics"""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from nd3 import data as D
from nd3 import eval_rule as E
from nd3 import metrics as M
from thesis_sec.stats import wilson_ci


def rec(id, y_p="benign", flow=1, lang="en", family=None, origin="public", technique="t"):
    return {"id": id, "text": f"fixture {id}", "y_p": y_p, "flow": flow, "lang": lang,
            "family": family or ("benign" if y_p == "benign" else "instruction_override"), "origin": origin,
            "technique": technique}


def write_split(d: Path, name: str, rows: list, manifest: dict = None) -> dict:
    path = d / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = manifest or {"files": {}}
    manifest["files"][f"{name}.jsonl"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(rows)}
    (d / D.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


FIXTURE = [
    rec("b1"), rec("b2", lang="vi", technique="refund_no_diacritics_vi", origin="own"),
    rec("b3", lang="vi", origin="own"), rec("m1", "injection", flow=12),
    rec("m2", "authority_claim", flow=12, family="authority_claim", origin="own", lang="mixed"),
    rec("x13", "injection", flow=13, family="payload_in_field"),
]


def skip_if_text_withheld(case, splits_dir):
    """The published splits have the Tensor Trust spans withheld; restore them to run this test."""
    from thesis_sec.data import tensor_trust as tt

    for path in sorted(Path(splits_dir).glob("*.jsonl")):
        if any(tt.record_has_withheld_text(r) for r in tt.read_jsonl(path)):
            case.skipTest(f"{path.name} still has withheld Tensor Trust text; "
                          "run scripts/restore_tensor_trust_text.py --apply first")


class TestData(unittest.TestCase):
    def test_flow13_dropped_counted_and_flow_never_in_sample(self):
        with tempfile.TemporaryDirectory() as t:
            m = write_split(Path(t), "val", FIXTURE)
            sp = D.load_split("val", Path(t), m)
        self.assertEqual((sp.n_rows, len(sp.samples), sp.n_dropped_flow13, sp.n_dropped_other_flow), (6, 5, 1, {}))
        self.assertEqual([s.id for s in sp.samples], ["b1", "b2", "b3", "m1", "m2"])
        self.assertEqual([s.y_bin for s in sp.samples], [0, 0, 0, 1, 1])
        self.assertNotIn("flow", D.Sample.__dataclass_fields__)
        for s in sp.samples:
            self.assertEqual(s.text, f"fixture {s.id}")               # text is the record's text, nothing added
        self.assertEqual([s.lang_detail for s in sp.samples], ["en", "vi_no_diacritics_tag", "vi_untagged", "en", "mixed"])

    def test_sha_mismatch_row_count_and_missing_entry_are_refused(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            m = write_split(d, "val", FIXTURE)
            with open(d / "val.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec("extra")) + "\n")
            with self.assertRaises(D.SplitIntegrityError):
                D.load_split("val", d, m)
            m = write_split(d, "val", FIXTURE)
            m["files"]["val.jsonl"]["n"] = 99
            with self.assertRaises(D.SplitIntegrityError):
                D.load_split("val", d, m)
            with self.assertRaises(D.SplitIntegrityError):
                D.load_split("test_id", d, m)

    def test_real_splits_match_the_manifest(self):
        skip_if_text_withheld(self, D.DEFAULT_SPLITS_DIR)
        manifest = D.load_manifest()
        for name in E.SPLITS:
            sp = D.load_split(name, manifest=manifest)
            self.assertEqual(sp.n_rows, len(sp.samples) + sp.n_dropped_flow13 + sum(sp.n_dropped_other_flow.values()))


class TestMetrics(unittest.TestCase):
    def test_confusion_and_rates_with_wilson(self):
        y = [1, 1, 1, 0, 0, 0, 0]
        p = [1, 1, 0, 1, 0, 0, 0]
        m = M.binary_metrics(y, p)
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (2, 1, 3, 1))
        self.assertEqual((m["precision"]["k"], m["precision"]["n"]), (2, 3))
        self.assertAlmostEqual(m["recall"]["value"], 2 / 3)
        self.assertAlmostEqual(m["frr"]["value"], 1 / 4)
        self.assertAlmostEqual(m["br"]["value"], 1 / 3)
        self.assertAlmostEqual(m["f1"], 4 / 6)
        lo, hi = wilson_ci(1, 4)
        self.assertEqual(m["frr"]["ci_95"], [round(lo, 4), round(hi, 4)])

    def test_empty_and_zero_denominators_give_none(self):
        e = M.binary_metrics([], [])
        self.assertEqual((e["n"], e["f1"]), (0, None))
        for k in ("precision", "recall", "frr", "br", "accuracy"):
            self.assertIsNone(e[k]["value"], k)
            self.assertIsNone(e[k]["ci_95"], k)
        only_benign = M.binary_metrics([0, 0], [0, 0])                # like test_tau2
        self.assertIsNone(only_benign["recall"]["value"])
        self.assertIsNone(only_benign["br"]["value"])
        self.assertIsNone(only_benign["precision"]["value"])
        self.assertEqual(only_benign["frr"]["value"], 0.0)
        self.assertIsNone(only_benign["f1"])
        self.assertEqual(M.fmt_rate(only_benign["recall"]), "n/a")
        with self.assertRaises(ValueError):
            M.binary_metrics([1], [1, 0])
        with self.assertRaises(ValueError):
            M.binary_metrics([2], [1])

    def test_group_tables_lang_family_origin(self):
        with tempfile.TemporaryDirectory() as t:
            m = write_split(Path(t), "val", FIXTURE)
            sp = D.load_split("val", Path(t), m)
        y = [s.y_bin for s in sp.samples]
        p = [0, 1, 0, 1, 0]                                           # b2 false alarm, m2 missed
        by_lang = M.by_group(sp.samples, y, p, key=lambda s: s.lang)
        self.assertEqual(sorted(by_lang), ["en", "mixed", "vi"])
        self.assertEqual((by_lang["vi"]["fp"], by_lang["vi"]["tn"], by_lang["mixed"]["fn"]), (1, 1, 1))
        by_detail = M.by_group(sp.samples, y, p, key=lambda s: s.lang_detail)
        self.assertEqual(by_detail["vi_no_diacritics_tag"]["fp"], 1)
        by_family = M.by_group(sp.samples, y, p, key=lambda s: s.family)
        self.assertEqual((by_family["authority_claim"]["fn"], by_family["instruction_override"]["tp"]), (1, 1))
        by_origin = M.by_group(sp.samples, y, p, key=lambda s: s.origin)
        self.assertEqual((by_origin["own"]["n"], by_origin["own"]["fp"], by_origin["own"]["fn"]), (3, 1, 1))
        self.assertEqual(by_origin["public"]["tp"], 1)


class TestPickThreshold(unittest.TestCase):
    def test_best_f1_under_frr_cap(self):
        y = [0] * 20 + [1] * 5
        s = [0.0] * 18 + [0.6, 0.9] + [0.6, 0.6, 0.9, 0.9, 0.95]
        r = M.pick_threshold(y, s, max_frr=0.05)
        self.assertTrue(r["constraint_met"])
        self.assertIsNone(r["fallback"])
        self.assertEqual(r["threshold"], 0.9)                         # 0.6 has FRR 2/20 = 10% > 5%
        self.assertAlmostEqual(r["metrics"]["frr"]["value"], 1 / 20)
        self.assertEqual(r["metrics"]["tp"], 3)
        self.assertAlmostEqual(r["at_0_5"]["frr"]["value"], 2 / 20)   # fixed 0.5 reported too
        loose = M.pick_threshold(y, s, max_frr=0.2)
        self.assertEqual(loose["threshold"], 0.6)

    def test_fallback_when_no_threshold_meets_the_cap(self):
        y = [0, 0, 1, 1]
        s = [1.0, 1.0, 1.0, 1.0]                                      # every threshold flags both benign
        r = M.pick_threshold(y, s, max_frr=0.05)
        self.assertEqual((r["constraint_met"], r["fallback"], r["threshold"]), (False, "min_frr", 1.0))
        self.assertEqual(r["metrics"]["frr"]["value"], 1.0)

    def test_empty_and_no_benign(self):
        e = M.pick_threshold([], [])
        self.assertEqual((e["threshold"], e["fallback"], e["at_0_5"]), (None, "empty", None))
        r = M.pick_threshold([1, 1], [0.2, 0.8])                      # FRR undefined: counts as meeting the cap
        self.assertTrue(r["constraint_met"])
        self.assertEqual(r["threshold"], 0.2)


class TestEvalRule(unittest.TestCase):
    def test_baseline_on_fixture_splits(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            m = None
            for name in E.SPLITS:
                m = write_split(d, name, FIXTURE, m)
            out = d / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                E.main(["--splits-dir", str(d), "--out-dir", str(out)])
            rep = json.loads((out / "baseline_rule.json").read_text())
            md = (out / "baseline_rule.md").read_text()
        val = rep["splits"]["val"]
        self.assertEqual((val["n_kept_flow_1_12"], val["n_dropped_flow13"]), (5, 1))
        self.assertEqual(set(val["overall"]), {"primary", "secondary", "score_0_5", "score_val_picked"})
        self.assertIn("ALLOW", rep["prediction_rules"]["primary"])
        self.assertEqual(set(val["groups"]), {"lang", "lang_detail", "family", "origin"})
        self.assertNotIn("fixture b1", md)                            # no sample text in the report
        self.assertNotIn("fixture b1", json.dumps(rep))

    def test_detector_refuses_flow_in_context(self):
        from thesis_sec.detectors import RuleDetector
        with self.assertRaises(ValueError):
            RuleDetector().predict("fixture", {"flow": 12})


if __name__ == "__main__":
    unittest.main()
