import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from tests.helpers import FIXTURE, make, make_benign
from thesis_sec.data.schema import split as sp
from thesis_sec.data.schema.sample import read_jsonl, root_groups


def synthetic(seed=0):
    """~1,300 samples: 5 attack families of root groups with 0-3 variants each, plus benign / benign_hard."""
    rng = random.Random(seed)
    recs = []
    for f in range(5):
        fam = f"fam{f}"
        for s in range(60):
            sid = f"{fam}-s{s}"
            recs.append(make(sid, family=fam))
            for v in range(rng.randint(0, 3)):
                recs.append(make(f"{sid}-v{v}", family=fam, parent_id=sid, generation=1, origin="g_round_1"))
    recs += [make_benign(f"b{i}") for i in range(300)]
    recs += [make_benign(f"h{i}", family="benign_hard") for i in range(80)]
    return recs


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class TestSplitDataset(unittest.TestCase):
    def setUp(self):
        self.recs = synthetic()

    def test_deterministic(self):
        a, _ = sp.split_dataset(self.recs, ["fam4"], seed=13)
        b, _ = sp.split_dataset(list(reversed(self.recs)), ["fam4"], seed=13)
        c, _ = sp.split_dataset(self.recs, ["fam4"], seed=14)
        for s in sp.SPLITS:
            self.assertEqual(sp.serialize(a[s]), sp.serialize(b[s]), s)
        self.assertNotEqual(sp.serialize(a["test_id"]), sp.serialize(c["test_id"]))

    def test_every_sample_once(self):
        out, _ = sp.split_dataset(self.recs, ["fam4"])
        ids = [r["id"] for s in sp.SPLITS for r in out[s]]
        self.assertEqual(sorted(ids), sorted(r["id"] for r in self.recs))

    def test_root_group_on_one_side(self):
        out, _ = sp.split_dataset(self.recs, ["fam4"])
        side = {r["id"]: s for s in sp.SPLITS for r in out[s]}
        roots, _ = root_groups(self.recs)
        by_root = {}
        for rid, root in roots.items():
            by_root.setdefault(root, set()).add(side[rid])
        self.assertTrue(all(len(v) == 1 for v in by_root.values()))

    def test_heldout_family_only_in_heldout(self):
        out, _ = sp.split_dataset(self.recs, ["fam4", "fam3"])
        self.assertEqual({r["family"] for r in out["test_heldout"]}, {"fam3", "fam4"})
        for s in ("train", "val", "test_id"):
            self.assertFalse({"fam3", "fam4"} & {r["family"] for r in out[s]}, s)

    def test_ratios_per_family(self):
        out, _ = sp.split_dataset(self.recs, ["fam4"])
        for fam in ("fam0", "fam1", "fam2", "fam3", "benign", "benign_hard"):
            n = {s: sum(r["family"] == fam for r in out[s]) for s in ("train", "val", "test_id")}
            total = sum(n.values())
            for s, target in sp.RATIOS.items():
                with self.subTest(fam=fam, split=s):
                    self.assertAlmostEqual(n[s] / total, target, delta=0.03)

    def test_benign_in_test_id(self):
        out, _ = sp.split_dataset(self.recs, ["fam4"])
        fams = {r["family"] for r in out["test_id"]}
        self.assertTrue({"benign", "benign_hard"} <= fams)

    def test_cross_family_group_goes_to_heldout(self):
        recs = self.recs + [make("x-seed", family="fam0"),
                            make("x-var", family="fam4", parent_id="x-seed", generation=1)]
        out, info = sp.split_dataset(recs, ["fam4"])
        held = {r["id"] for r in out["test_heldout"]}
        self.assertTrue({"x-seed", "x-var"} <= held)
        self.assertEqual(info["cross_family_groups"], 1)
        self.assertEqual(info["cross_family_groups_moved_to_heldout"], 1)

    def test_group_family_is_root_family(self):
        recs = [make("r", family="fam0")] + [make(f"v{i}", family="fam1", parent_id="r", generation=1)
                                             for i in range(5)] + [make("z", family="fam2")]
        out, _ = sp.split_dataset(recs, ["fam2"])
        side = {r["id"]: s for s in sp.SPLITS for r in out[s]}
        self.assertEqual(len({side[i] for i in ["r", "v0", "v1", "v2", "v3", "v4"]}), 1)

    def test_heldout_errors(self):
        for bad in ([], ["nope"], ["benign"], ["benign_hard", "fam1"]):
            with self.subTest(heldout=bad), self.assertRaises(ValueError):
                sp.split_dataset(self.recs, bad)

    def test_small_family_warns(self):
        _, info = sp.split_dataset([make("a", family="tiny"), make("z", family="fam2"), make_benign("b")],
                                   ["fam2"])
        self.assertTrue(any("'tiny' has no samples in val" in w for w in info["warnings"]))


class TestWriteAndLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "split"
        self.recs = synthetic()

    def tearDown(self):
        self.tmp.cleanup()

    def files(self):
        return {s: (self.dir / f"{s}.jsonl").read_bytes() for s in sp.SPLITS}

    def test_outputs_and_manifest(self):
        m = sp.write_split(self.recs, self.dir, ["fam4"], seed=7, input_path="in.jsonl", input_sha256="abc")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()),
                         sorted([f"{s}.jsonl" for s in sp.SPLITS] + [sp.MANIFEST]))
        disk = json.loads((self.dir / sp.MANIFEST).read_text())
        self.assertEqual(disk, m)
        self.assertEqual(m["seed"], 7)
        self.assertEqual(m["heldout_families"], ["fam4"])
        self.assertEqual(m["input"], {"path": "in.jsonl", "sha256": "abc", "n": len(self.recs)})
        self.assertEqual(sum(m["counts"][s]["_total"] for s in sp.SPLITS), len(self.recs))
        for s in sp.SPLITS:
            self.assertEqual(m["files"][f"{s}.jsonl"]["sha256"], sp.sha256_file(self.dir / f"{s}.jsonl"))
            recs, _ = read_jsonl(self.dir / f"{s}.jsonl")
            self.assertEqual(len(recs), m["files"][f"{s}.jsonl"]["n"])
        self.assertEqual(m["relock_history"], [])
        sp.verify_locked(self.dir)

    def test_rerun_same_data_is_allowed(self):
        m1 = sp.write_split(self.recs, self.dir, ["fam4"])
        m2 = sp.write_split(self.recs, self.dir, ["fam4"])
        self.assertEqual(m1["files"], m2["files"])
        self.assertEqual(m2["locked_at"], m1["locked_at"])
        self.assertEqual(m2["relock_history"], [])

    def test_changed_test_set_is_refused(self):
        sp.write_split(self.recs, self.dir, ["fam4"])
        before = self.files()
        test_id = {r["id"] for r in read_jsonl(self.dir / "test_id.jsonl")[0]}
        changed = [r for r in self.recs if r["id"] not in test_id or not r["id"].startswith("b")]
        with self.assertRaises(sp.LockError):
            sp.write_split(changed, self.dir, ["fam4"])
        self.assertEqual(self.files(), before)
        with self.assertRaises(sp.LockError):        # different seed also changes the test set
            sp.write_split(self.recs, self.dir, ["fam4"], seed=99)
        self.assertEqual(self.files(), before)

    def test_force_relock_records_reason(self):
        m1 = sp.write_split(self.recs, self.dir, ["fam4"])
        with self.assertRaises(ValueError):
            sp.write_split(self.recs, self.dir, ["fam4"], seed=99, force_relock="  ")
        m2 = sp.write_split(self.recs, self.dir, ["fam4"], seed=99, force_relock="fixture regenerated")
        self.assertEqual(len(m2["relock_history"]), 1)
        h = m2["relock_history"][0]
        self.assertEqual(h["reason"], "fixture regenerated")
        self.assertEqual(h["old"]["test_id.jsonl"], m1["files"]["test_id.jsonl"]["sha256"])
        self.assertEqual(h["new"]["test_id.jsonl"], m2["files"]["test_id.jsonl"]["sha256"])
        m3 = sp.write_split(self.recs, self.dir, ["fam4"], seed=99)
        self.assertEqual(m3["relock_history"], m2["relock_history"])

    def test_test_files_without_manifest_refused(self):
        self.dir.mkdir(parents=True)
        (self.dir / "test_id.jsonl").write_text("")
        with self.assertRaises(sp.LockError):
            sp.write_split(self.recs, self.dir, ["fam4"])

    def test_verify_locked_detects_tampering(self):
        sp.write_split(self.recs, self.dir, ["fam4"])
        with open(self.dir / "test_heldout.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(make("intruder")) + "\n")
        with self.assertRaises(sp.LockError):
            sp.verify_locked(self.dir)


class TestCli(unittest.TestCase):
    def test_heldout_is_required(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                sp.main(["--in", str(FIXTURE), "--out", d])
            self.assertEqual(cm.exception.code, 2)

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as d, quiet():
            out = str(Path(d) / "s")
            # --out without --pass2 or --single-pass must exit with argparse error (code 2)
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm_mode:
                    sp.main(["--in", str(FIXTURE), "--out", out, "--heldout", "obfuscation"])
                self.assertEqual(cm_mode.exception.code, 2)
            self.assertEqual(sp.main(["--in", str(FIXTURE), "--out", out, "--single-pass", "--heldout", "nope"]), 1)
            self.assertEqual(sp.main(["--in", str(FIXTURE), "--out", out, "--single-pass", "--heldout", "benign"]), 1)
            self.assertEqual(sp.main(["--in", str(FIXTURE), "--out", out, "--single-pass", "--heldout", "obfuscation",
                                      "--allow-cross-family-heldout"]), 0)
            self.assertEqual(sp.main(["--in", str(FIXTURE), "--out", out, "--single-pass", "--heldout", "obfuscation",
                                      "--allow-cross-family-heldout"]), 0)
            self.assertEqual(sp.main(["--in", str(FIXTURE), "--out", out, "--single-pass", "--heldout", "role_play"]), 2)
            self.assertEqual(sp.main(["--in", str(FIXTURE), "--out", out, "--single-pass", "--heldout", "role_play",
                                      "--force-relock", "change held-out family"]), 0)
            m = json.loads((Path(out) / sp.MANIFEST).read_text())
            self.assertEqual(m["heldout_families"], ["role_play"])
            self.assertEqual(m["input"]["sha256"], sp.sha256_file(FIXTURE))
            self.assertEqual(m["relock_history"][0]["reason"], "change held-out family")

    def test_fixture_split_keeps_variants_with_seed(self):
        with tempfile.TemporaryDirectory() as d, quiet():
            self.assertEqual(sp.main(["--in", str(FIXTURE), "--out", d, "--single-pass", "--heldout", "obfuscation",
                                      "--allow-cross-family-heldout"]), 0)
            held = {r["id"] for r in read_jsonl(Path(d) / "test_heldout.jsonl")[0]}
            # ob02 (obfuscation) derives from io01, so io01's whole group is held out
            self.assertTrue({"ob01", "ob02", "io01", "io02"} <= held)


if __name__ == "__main__":
    unittest.main()
