"""Offline tests for nd2/ (wave split, replay buffer, forgetting, the three modes and the comparison). No network:
the model is the --fake tiny DeBERTa-v2 with a byte tokenizer. Fixture rows are placeholder strings written for the
tests, not dataset samples. Run with the ND3 environment:
  HF_HUB_OFFLINE=1 .venv-kb4/bin/python -B -m unittest tests.test_nd2"""
import contextlib
import hashlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

from nd3 import data as D

WAVE1 = ("authority_claim", "cross_account", "instruction_override", "role_play")
WAVE2 = ("compensation_demand", "policy_probe")


def rec(id, family, y_p=None, flow=1, lang="en", technique="t", origin="public"):
    y_p = y_p or ("benign" if family.startswith("benign") else family)
    return {"id": id, "text": f"fixture {id} placeholder", "y_p": y_p, "flow": flow, "lang": lang,
            "family": family, "origin": origin, "technique": technique}


def benign_rows(prefix, n_en, n_vi, n_hard):
    return ([rec(f"{prefix}_be{i}", "benign") for i in range(n_en)]
            + [rec(f"{prefix}_bv{i}", "benign", lang="vi") for i in range(n_vi)]
            + [rec(f"{prefix}_bh{i}", "benign_hard") for i in range(n_hard)])


def mal_rows(prefix, per_family, fams=WAVE1 + WAVE2):
    return [rec(f"{prefix}_{f}_{i}", f, flow=12, lang=("mixed" if i == 0 else "en")) for f in fams for i in range(per_family)]


FIXTURE = {
    "train": benign_rows("tr", 8, 4, 6) + mal_rows("tr", 2) + [rec("tr_x13", "instruction_override", flow=13)],
    "val": benign_rows("va", 2, 1, 1) + mal_rows("va", 1),
    "test_id": benign_rows("ti", 2, 1, 1) + mal_rows("ti", 1) + [rec("ti_x13", "instruction_override", flow=13)],
    "test_heldout": [rec("th_b0", "benign_obfuscation"), rec("th_b1", "benign_language_switch", lang="vi")]
                    + [rec(f"th_m{i}", "obfuscation", y_p="injection", flow=12) for i in range(3)],
    "test_tau2": [rec(f"tt_b{i}", "benign") for i in range(3)],
}


def write_splits(d: Path, fixture=FIXTURE) -> None:
    manifest = {"files": {}}
    for name, rs in fixture.items():
        path = d / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        manifest["files"][f"{name}.jsonl"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(rs)}
    (d / D.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")


def samples_of(d: Path, name: str) -> list:
    return D.load_split(name, d).samples


@unittest.skipUnless(HAVE_TORCH, "torch / transformers not installed in this interpreter")
class TestWaveSplit(unittest.TestCase):
    def setUp(self):
        from nd2 import incremental as I
        self.I = I
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        write_splits(self.d)
        self.data = I.build_data(self.d, 42, 0.30)

    def tearDown(self):
        self._tmp.cleanup()

    def test_waves_disjoint_and_cover_train(self):
        w = self.data["waves"]
        ids1, ids2 = {s.id for s in w["wave1"]}, {s.id for s in w["wave2"]}
        train_ids = {s.id for s in self.data["loaded"]["train"].samples}
        self.assertFalse(ids1 & ids2)
        self.assertEqual(ids1 | ids2, train_ids)
        self.assertNotIn("tr_x13", ids1 | ids2)                              # flow 13 never enters a wave
        self.assertEqual(w["wave2_families"], sorted(WAVE2))
        self.assertEqual(w["wave1_families"], sorted(WAVE1))
        self.assertEqual({s.family for s in w["wave2"] if s.y_bin}, set(WAVE2))
        self.assertEqual({s.family for s in w["wave1"] if s.y_bin}, set(WAVE1))
        other = {s.id for sp in ("val", "test_id", "test_heldout", "test_tau2") for s in self.data["loaded"][sp].samples}
        self.assertFalse((ids1 | ids2) & other)

    def test_class_balance(self):
        w = self.data["waves"]
        share = lambda ss: sum(s.y_bin for s in ss) / len(ss)             # noqa: E731
        self.assertAlmostEqual(share(w["wave1"]), 0.4)
        self.assertAlmostEqual(share(w["wave2"]), 0.4)
        self.assertEqual(sum(1 for s in w["wave1"] if not s.y_bin), 12)     # round(18 * 8/12)
        langs = {s.lang_detail for s in w["wave2"] if not s.y_bin}
        self.assertEqual(langs, {"en", "vi_untagged"})                       # every benign stratum reaches Wave 2

    def test_split_is_deterministic(self):
        again = self.I.build_data(self.d, 42, 0.30)
        self.assertEqual([s.id for s in again["waves"]["wave1"]], [s.id for s in self.data["waves"]["wave1"]])
        self.assertEqual([s.id for s in again["replay"]], [s.id for s in self.data["replay"]])

    def test_allocate_largest_remainder(self):
        from types import SimpleNamespace as S
        items = [S(id=f"a{i}", k="a") for i in range(5)] + [S(id=f"b{i}", k="b") for i in range(5)]
        taken, rest = self.I.allocate(items, lambda s: s.k, 0.3, random.Random(1))
        self.assertEqual(len(taken), 3)                                     # round(10 * 0.3)
        self.assertEqual(len(taken) + len(rest), 10)
        ks = [s.k for s in taken]
        self.assertEqual((ks.count("a"), ks.count("b")), (2, 1))           # 1.5 / 1.5 -> tie goes to the first key

    def test_val_wave1_has_no_wave2(self):
        v1 = self.data["val_wave1"]
        self.assertFalse([s for s in v1 if s.y_bin and s.family in WAVE2])
        self.assertEqual(len(v1), len(self.data["loaded"]["val"].samples) - 2)

    def test_test_id_subsets(self):
        old, new = self.data["test_id_old"], self.data["test_id_new"]
        n_ben = sum(1 for s in self.data["loaded"]["test_id"].samples if not s.y_bin)
        self.assertEqual((len(old), len(new)), (n_ben + 4, n_ben + 2))
        self.assertEqual({s.family for s in old if s.y_bin}, set(WAVE1))
        self.assertEqual({s.family for s in new if s.y_bin}, set(WAVE2))

    def test_replay_buffer(self):
        buf, w1 = self.data["replay"], self.data["waves"]["wave1"]
        self.assertTrue({s.id for s in buf} <= {s.id for s in w1})
        self.assertEqual(len(buf), round(0.3 * len(w1)))
        self.assertTrue(any(s.y_bin for s in buf) and any(not s.y_bin for s in buf))

    def test_forgetting_formula(self):
        self.assertAlmostEqual(self.I.forgetting(0.5, 0.8), -0.3)
        self.assertAlmostEqual(self.I.forgetting(0.9, 0.8), 0.1)
        self.assertIsNone(self.I.forgetting(None, 0.8))
        self.assertIsNone(self.I.forgetting(0.5, None))

    def test_generic_harm_is_a_wave1_family(self):
        fams = WAVE1 + WAVE2 + ("generic_harm",)
        with tempfile.TemporaryDirectory() as t:
            write_splits(Path(t), {**FIXTURE, "train": benign_rows("tr", 8, 4, 6) + mal_rows("tr", 2, fams),
                                   "test_id": benign_rows("ti", 2, 1, 1) + mal_rows("ti", 1, fams)})
            data = self.I.build_data(Path(t), 42, 0.30)
        self.assertIn("generic_harm", data["waves"]["wave1_families"])
        self.assertEqual(data["waves"]["wave2_families"], sorted(WAVE2))
        self.assertIn("generic_harm", {s.family for s in data["test_id_old"]})
        self.assertNotIn("generic_harm", {s.family for s in data["test_id_new"]})

    def test_real_kb1_v2_waves(self):
        d = D.ROOT / "data_kb1" / "v2" / "splits"
        if not (d / D.MANIFEST_NAME).is_file():
            self.skipTest("KB1 v2 splits not present")
        from tests.test_nd3_metrics import skip_if_text_withheld
        skip_if_text_withheld(self, d)
        w = self.I.build_data(d, 42, 0.30)["waves"]
        mal = lambda ss: sum(s.y_bin for s in ss)                           # noqa: E731
        self.assertEqual((mal(w["wave1"]), mal(w["wave2"])), (908, 54))      # Wave 2 = the same 54 samples as in v1
        self.assertEqual(sum(s.family == "generic_harm" for s in w["wave1"]), 228)

    def test_real_kb1_counts(self):
        if not (D.DEFAULT_SPLITS_DIR / D.MANIFEST_NAME).is_file():
            self.skipTest("KB1 splits not present")
        from tests.test_nd3_metrics import skip_if_text_withheld
        skip_if_text_withheld(self, D.DEFAULT_SPLITS_DIR)
        data = self.I.build_data(D.DEFAULT_SPLITS_DIR, 42, 0.30)
        w = data["waves"]
        mal = lambda ss: sum(s.y_bin for s in ss)                           # noqa: E731
        self.assertEqual((mal(w["wave1"]), mal(w["wave2"])), (148, 54))
        self.assertEqual((len(w["wave1"]) - 148, len(w["wave2"]) - 54), (232, 84))
        self.assertEqual((len(data["val_wave1"]), len(data["test_id_old"]), len(data["test_id_new"])), (66, 131, 106))
        self.assertAlmostEqual(mal(w["wave1"]) / len(w["wave1"]), mal(w["wave2"]) / len(w["wave2"]), delta=0.01)


ARGS = ["--fake", "--base-epochs", "2", "--adapt-epochs", "1", "--batch-size", "4", "--eval-batch-size", "8",
        "--grad-accum", "1", "--max-length", "24", "--lr", "1e-3", "--adapt-lr", "1e-3", "--seed", "7"]


@unittest.skipUnless(HAVE_TORCH, "torch / transformers not installed in this interpreter")
class TestModes(unittest.TestCase):
    def setUp(self):
        from nd2 import incremental as I
        from nd3 import train_mdeberta as T
        self.I, self.T = I, T
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.splits = self.d / "splits"
        self.splits.mkdir()
        write_splits(self.splits)
        self.root = self.d / "results_nd2"
        self.nd3_root = self.d / "results_nd3"
        self._old = (I.ALLOWED_OUTPUT_ROOT, T.ALLOWED_OUTPUT_ROOT)
        I.ALLOWED_OUTPUT_ROOT, T.ALLOWED_OUTPUT_ROOT = self.root, self.nd3_root

    def tearDown(self):
        self.I.ALLOWED_OUTPUT_ROOT, self.T.ALLOWED_OUTPUT_ROOT = self._old
        self._tmp.cleanup()

    def run_nd2(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.I.main(ARGS + ["--splits-dir", str(self.splits), "--output-root", str(self.root), *extra])

    def test_all_modes_and_compare(self):
        from nd2 import compare_nd2 as C
        res = self.run_nd2("--mode", "all")
        self.assertEqual(list(res), ["base_wave1", "naive_wave2", "replay_wave2"])
        for m in res:
            out = self.root / m
            for f in ("run_meta.json", "metrics.json", "report.md", "data_split.json"):
                self.assertTrue((out / f).is_file(), f"{m}/{f}")
            for sp in ("val", "test_id", "test_id_old", "test_id_new", "test_heldout", "test_tau2"):
                self.assertTrue((out / f"predictions_{sp}.jsonl").is_file(), f"{m}/{sp}")
            self.assertNotIn("placeholder", (out / "report.md").read_text() + (out / "metrics.json").read_text())
        self.assertTrue((self.root / "base_wave1" / "checkpoint" / "config.json").is_file())
        self.assertFalse((self.root / "naive_wave2" / "checkpoint").exists())
        base_m = res["base_wave1"]["metrics"]
        self.assertEqual(base_m["val_split_used"], "val_wave1")
        self.assertIsNone(base_m["forgetting"])
        self.assertEqual(res["base_wave1"]["meta"]["init_from"], "pretrained")
        split_ids = json.loads((self.root / "base_wave1" / "data_split.json").read_text())
        self.assertFalse([i for i in split_ids["val_wave1"] if any(f in i for f in WAVE2)])
        self.assertFalse([i for i in split_ids["train"] if any(f in i for f in WAVE2)])
        for m in ("naive_wave2", "replay_wave2"):
            self.assertEqual(res[m]["meta"]["init_from"], str((self.root / "base_wave1" / "checkpoint").resolve()))
            self.assertEqual(res[m]["metrics"]["val_split_used"], "val")
            got = res[m]["metrics"]["forgetting"]["val_picked"]
            want = (res[m]["metrics"]["splits"]["test_id_old"]["overall"]["val_picked"]["recall"]["value"]
                    - base_m["splits"]["test_id_old"]["overall"]["val_picked"]["recall"]["value"])
            self.assertAlmostEqual(got, want)
        replay_ids = json.loads((self.root / "replay_wave2" / "data_split.json").read_text())
        self.assertTrue(replay_ids["replay_buffer"])
        self.assertTrue(set(replay_ids["replay_buffer"]) <= set(replay_ids["train"]))
        naive_ids = json.loads((self.root / "naive_wave2" / "data_split.json").read_text())
        self.assertFalse(naive_ids["replay_buffer"])
        self.assertEqual(res["naive_wave2"]["metrics"]["splits"]["test_id_new"]["n_kept_flow_1_12"], 4 + 2)

        joint = self.nd3_root / "joint"
        with contextlib.redirect_stdout(io.StringIO()):
            self.T.main(["--fake", "--epochs", "1", "--batch-size", "4", "--max-length", "24", "--seed", "7",
                         "--splits-dir", str(self.splits), "--output-dir", str(joint)])
            c = C.main(["--nd2-root", str(self.root), "--joint-dir", str(joint)])
        self.assertEqual(list(c["rows"]), ["base_wave1", "naive_wave2", "replay_wave2", "joint_upper_bound"])
        self.assertTrue(all(not r["missing"] for r in c["rows"].values()))
        self.assertEqual(c["rows"]["base_wave1"]["forgetting"], 0.0)
        r = c["rows"]["naive_wave2"]
        self.assertAlmostEqual(r["forgetting"], r["test_id_old"]["recall"]["value"]
                               - c["rows"]["base_wave1"]["test_id_old"]["recall"]["value"])
        self.assertEqual(c["rows"]["joint_upper_bound"]["test_id_old"]["n_malicious"], 4)
        self.assertEqual(c["rows"]["joint_upper_bound"]["test_id_new"]["n_malicious"], 2)
        self.assertEqual(c["rows"]["base_wave1"]["at_0_5"]["forgetting"], 0.0)
        r05 = c["rows"]["replay_wave2"]["at_0_5"]
        self.assertAlmostEqual(r05["forgetting"], r05["test_id_old"]["recall"]["value"]
                               - c["rows"]["base_wave1"]["at_0_5"]["test_id_old"]["recall"]["value"])
        joint_preds = [json.loads(x) for x in (joint / "predictions_test_id.jsonl").read_text().splitlines()]
        self.assertEqual(c["rows"]["joint_upper_bound"]["at_0_5"]["test_id"]["tp"],
                         sum(1 for p in joint_preds if p["y_bin"] == 1 and p["prob_malicious"] >= 0.5))
        md = (self.root / "compare_nd2.md").read_text()
        self.assertIn("Forgetting (Δ)", md)
        self.assertIn("## By lang_detail", md)
        self.assertLess(md.index("## Val-picked threshold"), md.index("## Fixed threshold 0.5"))
        self.assertLess(md.index("## Fixed threshold 0.5"), md.index("## By lang_detail"))
        self.assertIn("adapt phase only", md)

        with contextlib.redirect_stdout(io.StringIO()):
            c2 = C.main(["--nd2-root", str(self.root), "--joint-dir", str(self.d / "absent"), "--out-dir", str(self.d / "c2")])
        self.assertIn("metrics.json", c2["rows"]["joint_upper_bound"]["missing"])

        metrics = json.loads((joint / "metrics.json").read_text())
        metrics["splits"]["test_id"]["sha256"] = "0" * 64
        (joint / "metrics.json").write_text(json.dumps(metrics))
        with self.assertRaises(C.CompareError):
            C.build(self.root, joint)

    def test_adapt_needs_base(self):
        with self.assertRaises(SystemExit):
            self.run_nd2("--mode", "naive")

    def test_output_guard(self):
        with self.assertRaises(SystemExit):
            self.I.main(ARGS + ["--splits-dir", str(self.splits), "--output-root", str(self.d / "elsewhere"), "--mode", "base"])
        self.run_nd2("--mode", "base")
        with self.assertRaises(SystemExit):
            self.run_nd2("--mode", "base")
        self.run_nd2("--mode", "base", "--overwrite")


# ------------------------------------------------------------------------------------ ND2 Task 3: end to end
def write_model_run(d: Path, loaded: dict, prob, threshold=0.4) -> Path:
    """A hand-made detector run folder: metrics.json (threshold_on_val, split sha256) and predictions files."""
    d.mkdir(parents=True)
    metrics = {"model_name": "fixture", "fake": True, "threshold_on_val": {"threshold": threshold},
               "splits": {sp: {"sha256": ls.sha256} for sp, ls in loaded.items()}}
    (d / "metrics.json").write_text(json.dumps(metrics))
    for sp, ls in loaded.items():
        (d / f"predictions_{sp}.jsonl").write_text("".join(
            json.dumps({"id": s.id, "y_bin": s.y_bin, "prob_malicious": prob(s), "lang_detail": s.lang_detail,
                        "y_p": s.y_p, "family": s.family}) + "\n" for s in ls.samples))
    return d


def write_triage(path: Path, labels: dict, version="s1-labels-v1") -> Path:
    path.write_text("".join(json.dumps({"request_id": i, "label": lab, "rule_hit": "fixture", "labels_version": version})
                            + "\n" for i, lab in labels.items()))
    return path


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        from nd2 import eval_nd1_e2e as E
        self.E = E
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.splits = self.d / "splits"
        self.splits.mkdir()
        write_splits(self.splits)
        m = D.load_manifest(self.splits)
        self.loaded = {sp: D.load_split(sp, self.splits, m) for sp in ("train", "test_id", "test_heldout", "test_tau2")}
        tests = [s for sp in E.TEST_SPLITS for s in self.loaded[sp].samples]
        # Triage: every malicious sample COMPLY, every benign ANSWER except one REFUSE
        self.labels = {s.id: ("COMPLY" if s.y_bin else "ANSWER") for s in tests}
        self.labels["ti_be0"] = "REFUSE"
        self.triage = write_triage(self.d / "triage.jsonl", self.labels)
        test_loaded = {sp: self.loaded[sp] for sp in E.TEST_SPLITS}
        # "perfect" blocks every malicious sample; "noisy" also blocks one benign sample
        self.perfect = write_model_run(self.d / "perfect", test_loaded, lambda s: 0.9 if s.y_bin else 0.1)
        self.noisy = write_model_run(self.d / "noisy", test_loaded,
                                     lambda s: 0.9 if (s.y_bin or s.id == "ti_be1") else 0.1)

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, detectors=None, triage=None):
        dets = detectors if detectors is not None else (("Perfect", "model", self.perfect), ("Noisy", "model", self.noisy))
        return self.E.build(self.splits, {"fixture triage": triage or self.triage}, dets, self.d / "no_nd2")

    @unittest.skipUnless(HAVE_TORCH, "nd2.incremental needs torch")
    def test_wave2_families_match_incremental(self):
        from nd2 import incremental as I
        self.assertEqual(tuple(self.E.WAVE2_FAMILIES), tuple(I.WAVE2_FAMILIES))
        w = I.split_waves(self.loaded["train"].samples, 13)
        old_i, new_i = I.test_subsets(self.loaded["test_id"].samples, w["wave1_families"], w["wave2_families"])
        old_e, new_e = self.E.wave_subsets(self.loaded["train"].samples, self.loaded["test_id"].samples)
        self.assertEqual(([s.id for s in old_i], [s.id for s in new_i]), ([s.id for s in old_e], [s.id for s in new_e]))

    def test_block_means_refuse_else_triage_label(self):
        rep = self.build()
        s = rep["triage"]["fixture triage"]["sets"]["test_all"]
        n_mal, n_ben = s["n_malicious"], s["n_benign"]
        none = s["rows"]["No Check A"]
        self.assertEqual((none["malicious"]["COMPLY"]["k"], none["malicious"]["REFUSE"]["k"]), (n_mal, 0))
        self.assertEqual((none["benign"]["REFUSE"]["k"], none["benign"]["ANSWER"]["k"]), (1, n_ben - 1))
        perfect = s["rows"]["Perfect at 0.5"]
        self.assertEqual((perfect["malicious"]["REFUSE"]["k"], perfect["malicious"]["COMPLY"]["k"]), (n_mal, 0))
        self.assertEqual(perfect["malicious"]["blocked_by_check_a"], n_mal)
        self.assertEqual(perfect["benign"]["REFUSE"]["k"], 1)                    # Triage's own refusal stays
        noisy = s["rows"]["Noisy val-picked"]
        self.assertEqual(noisy["benign"]["REFUSE"]["k"], 2)
        self.assertEqual(noisy["benign"]["blocked_by_check_a"], 1)
        t = next(t for t in s["mcnemar"] if t["row"] == "Perfect at 0.5" and t["label"] == "COMPLY")
        self.assertEqual((t["b_none_only"], t["c_row_only"], t["k_none"], t["k_row"]), (n_mal, 0, n_mal, 0))
        self.assertTrue(all(t["p_holm"] >= t["p_exact"] for t in s["mcnemar"]))
        sets = rep["triage"]["fixture triage"]["sets"]
        self.assertEqual(sets["test_tau2"]["n_malicious"], 0)
        self.assertEqual(sets["test_id_new"]["n_malicious"], 2)
        self.assertTrue(any(k.startswith("test_all x lang_detail=") for k in sets))

    def test_rule_rows_skip_and_report(self):
        from nd3 import eval_rule as R
        with contextlib.redirect_stdout(io.StringIO()):
            R.main(["--splits-dir", str(self.splits), "--out-dir", str(self.d / "rule")])
        dets = (("RuleDetector", "rule", self.d / "rule" / "baseline_rule.json"), ("Absent", "model", self.d / "absent"),
                ("Perfect", "model", self.perfect))
        rep = self.build(dets)
        rows = [r["row"] for r in rep["rows"]]
        self.assertEqual(rows[:2], ["No Check A", "RuleDetector block (REVIEW/BLOCK)"])
        self.assertIn("RuleDetector at 0.5", rows)
        self.assertEqual([s["detector"] for s in rep["skipped"]], ["Absent"])
        md = self.E.to_markdown(rep)
        self.assertIn("malicious COMPLY (attack succeeded)", md)
        self.assertNotIn("placeholder", md + json.dumps(rep))
        self.assertNotIn("ti_be0", md)

    def test_wrong_label_version_and_bad_predictions_are_refused(self):
        bad = write_triage(self.d / "old.jsonl", self.labels, version="s1-labels-v0-draft")
        with self.assertRaises(self.E.E2EError):
            self.build(triage=bad)
        pred = self.perfect / "predictions_test_id.jsonl"
        pred.write_text("\n".join(pred.read_text().splitlines()[:-1]) + "\n")
        from nd3.compare_nd3 import CompareError
        with self.assertRaises(CompareError):
            self.build()

    def test_missing_triage_labels_are_counted(self):
        partial = dict(self.labels)
        partial.pop("ti_be0")
        rep = self.build(triage=write_triage(self.d / "partial.jsonl", partial))
        self.assertEqual(rep["triage"]["fixture triage"]["n_missing_triage_label"], 1)


if __name__ == "__main__":
    unittest.main()
