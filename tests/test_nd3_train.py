"""Offline tests for nd3/train_mdeberta.py and nd3/compare_nd3.py. No network and no download: the model is the
--fake tiny DeBERTa-v2 with a byte tokenizer. Fixture rows are placeholder strings written for the tests, not
dataset samples. Needs torch + transformers; run with the ND3 environment:
  .venv-kb4/bin/python -B -m unittest tests.test_nd3_train"""
import contextlib
import hashlib
import io
import json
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


def rec(id, y_p="benign", flow=1, lang="en", origin="public", technique="t"):
    return {"id": id, "text": f"fixture {id} placeholder", "y_p": y_p, "flow": flow, "lang": lang,
            "family": "benign" if y_p == "benign" else f"family_{y_p}", "origin": origin, "technique": technique}


def rows(prefix, n_benign, n_mal, with_flow13=True):
    out = [rec(f"{prefix}_b{i}", lang=("vi" if i % 3 == 1 else "en"),
               technique=("x_no_diacritics_vi" if i % 3 == 1 and i % 2 else "t")) for i in range(n_benign)]
    out += [rec(f"{prefix}_m{i}", y_p=("injection" if i % 2 else "authority_claim"), flow=12,
                lang=("mixed" if i == 0 else "en"), origin=("own" if i % 2 else "public")) for i in range(n_mal)]
    if with_flow13:
        out.append(rec(f"{prefix}_x13", y_p="injection", flow=13))
    return out


UNK_ROW = rec("ti_unk") | {"text": "fixture \U0001F642 placeholder \U0001F642"}    # 2 chars outside the BMP
FIXTURE = {"train": rows("tr", 6, 6), "val": rows("va", 4, 4), "test_id": rows("ti", 3, 3) + [UNK_ROW],
           "test_heldout": rows("th", 2, 3, with_flow13=False), "test_tau2": rows("tt", 3, 0, with_flow13=False)}


def write_splits(d: Path, fixture=FIXTURE) -> None:
    manifest = {"files": {}}
    for name, rs in fixture.items():
        path = d / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        manifest["files"][f"{name}.jsonl"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": len(rs)}
    (d / D.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")


BASE_ARGS = ["--fake", "--epochs", "2", "--batch-size", "2", "--eval-batch-size", "4", "--grad-accum", "2",
             "--max-length", "24", "--lr", "1e-3", "--seed", "7"]


@unittest.skipUnless(HAVE_TORCH, "torch / transformers not installed in this interpreter")
class TestTrainFake(unittest.TestCase):
    def setUp(self):
        from nd3 import train_mdeberta as T
        self.T = T
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.splits = self.d / "splits"
        self.splits.mkdir()
        write_splits(self.splits)
        self.root = self.d / "results_nd3"
        self._old_root = T.ALLOWED_OUTPUT_ROOT
        T.ALLOWED_OUTPUT_ROOT = self.root

    def tearDown(self):
        self.T.ALLOWED_OUTPUT_ROOT = self._old_root
        self._tmp.cleanup()

    def run_main(self, name, *extra):
        out = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            res = self.T.main(BASE_ARGS + ["--splits-dir", str(self.splits), "--output-dir", str(out), *extra])
        return out, res

    def test_outputs(self):
        out, _ = self.run_main("run")
        for f in ("run_meta.json", "metrics.json", "report.md"):
            self.assertTrue((out / f).is_file(), f)
        meta = json.loads((out / "run_meta.json").read_text())
        metrics = json.loads((out / "metrics.json").read_text())
        for k in ("git_commit", "git_dirty", "device", "hyperparams", "timing", "epoch_log", "best_epoch", "val_threshold"):
            self.assertIn(k, meta)
        self.assertEqual(meta["device"], "cpu")
        self.assertEqual(meta["hyperparams"]["seed"], 7)
        self.assertEqual(len(meta["epoch_log"]), 2)
        self.assertIn(meta["best_epoch"], (1, 2))
        self.assertIsNotNone(meta["timing"]["train_seconds"])
        self.assertEqual(meta["timing"]["optimizer_steps"], 2 * 3)          # 12 samples / 2 per batch / accum 2
        self.assertEqual(set(metrics["splits"]), {"val", "test_id", "test_heldout", "test_tau2"})
        val = metrics["splits"]["val"]
        self.assertEqual((val["n_kept_flow_1_12"], val["n_dropped_flow13"]), (8, 1))
        self.assertEqual(set(val["overall"]), {"at_0_5", "val_picked"})
        self.assertEqual(set(val["groups"]["val_picked"]), {"lang_detail", "y_p", "family", "origin"})
        self.assertEqual(metrics["threshold_on_val"]["threshold"], meta["val_threshold"])
        self.assertEqual(metrics["train"]["n_kept_flow_1_12"], 12)
        self.assertIsNone(metrics["splits"]["test_tau2"]["overall"]["at_0_5"]["recall"]["value"])   # no malicious
        report = (out / "report.md").read_text()
        self.assertIn("## By lang_detail (val_picked)", report)
        self.assertNotIn("placeholder", report + json.dumps(metrics) + json.dumps(meta))   # no sample text

    def test_predictions(self):
        out, _ = self.run_main("run")
        for sp, rs in FIXTURE.items():
            path = out / f"predictions_{sp}.jsonl"
            if sp == "train":
                self.assertFalse(path.exists())
                continue
            preds = [json.loads(x) for x in path.read_text().splitlines()]
            kept = [r for r in rs if r["flow"] in (1, 12)]
            self.assertEqual([p["id"] for p in preds], [r["id"] for r in kept])
            for p in preds:
                self.assertEqual(set(p), {"id", "y_bin", "prob_malicious", "lang_detail", "y_p", "family"})
                self.assertTrue(0.0 <= p["prob_malicious"] <= 1.0)
            self.assertNotIn("x13", path.read_text())                          # flow 13 never scored

    def test_same_seed_same_predictions(self):
        a, _ = self.run_main("a")
        b, _ = self.run_main("b")
        self.assertEqual((a / "predictions_test_id.jsonl").read_text(), (b / "predictions_test_id.jsonl").read_text())

    def test_freeze_embeddings(self):
        out, res = self.run_main("frozen", "--freeze-embeddings")
        p = res["meta"]["params"]
        self.assertGreater(p["frozen_embeddings"], 0)
        self.assertEqual(p["trainable"], p["total"] - p["frozen_embeddings"])
        self.assertTrue(res["meta"]["hyperparams"]["freeze_embeddings"])

    def test_freeze_keeps_embedding_weights(self):
        from transformers import AutoModelForSequenceClassification, DebertaV2Config
        import torch
        torch.manual_seed(0)
        cfg = DebertaV2Config(vocab_size=258, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                              intermediate_size=32, max_position_embeddings=16, num_labels=2, pad_token_id=0)
        model = AutoModelForSequenceClassification.from_config(cfg)
        self.T.freeze_embeddings(model)
        before = model.get_input_embeddings().weight.detach().clone()
        opt = torch.optim.AdamW(self.T.param_groups(model, 0.01), lr=0.1)
        trainable = {id(p) for g in opt.param_groups for p in g["params"]}
        self.assertNotIn(id(model.get_input_embeddings().weight), trainable)
        x = torch.randint(1, 258, (2, 8))
        model(input_ids=x, labels=torch.tensor([0, 1])).loss.backward()
        opt.step()
        self.assertTrue(torch.equal(before, model.get_input_embeddings().weight))

    def test_max_steps(self):
        _, res = self.run_main("short", "--max-steps", "1", "--epochs", "3")
        meta = res["meta"]
        self.assertEqual(meta["timing"]["optimizer_steps"], 1)
        self.assertEqual(meta["timing"]["planned_optimizer_steps"], 1)
        self.assertEqual(len(meta["epoch_log"]), 1)
        self.assertTrue(meta["epoch_log"][0]["stopped_by_max_steps"])
        self.assertEqual(meta["epoch_log"][0]["train_samples_seen"], 4)
        self.assertIsNotNone(meta["timing"]["mean_seconds_per_optimizer_step"])

    def test_checkpoint_only_when_asked(self):
        out, _ = self.run_main("nockpt")
        self.assertFalse((out / "checkpoint").exists())
        out, _ = self.run_main("ckpt", "--save-checkpoint")
        self.assertTrue((out / "checkpoint" / "config.json").is_file())

    def test_output_dir_guard(self):
        with self.assertRaises(SystemExit):
            self.T.main(BASE_ARGS + ["--splits-dir", str(self.splits), "--output-dir", str(self.d / "elsewhere")])
        self.run_main("once")
        with self.assertRaises(SystemExit):
            self.run_main("once")
        self.run_main("once", "--overwrite")

    def test_device_unavailable(self):
        import torch
        if torch.cuda.is_available():
            self.skipTest("CUDA present")
        with self.assertRaises(SystemExit):
            self.T.resolve_device("cuda")

    def test_selection_tie_break(self):
        better = self.T.better
        self.assertTrue(better({"val_f1": 0.5, "val_loss": 0.9}, None))
        self.assertTrue(better({"val_f1": 0.6, "val_loss": 0.9}, {"val_f1": 0.5, "val_loss": 0.1}))
        self.assertTrue(better({"val_f1": 0.5, "val_loss": 0.2}, {"val_f1": 0.5, "val_loss": 0.3}))
        self.assertFalse(better({"val_f1": 0.5, "val_loss": 0.3}, {"val_f1": 0.5, "val_loss": 0.3}))
        self.assertFalse(better({"val_f1": None, "val_loss": 0.1}, {"val_f1": 0.0, "val_loss": 0.9}))

    def test_sample_has_no_flow(self):
        self.assertNotIn("flow", D.Sample.__dataclass_fields__)

    def test_model_source_in_run_meta(self):
        _, res = self.run_main("src", "--model-revision", "refs/pr/5", "--tokenizer-revision", "main")
        src = json.loads((res["out"] / "run_meta.json").read_text())["model_source"]
        self.assertEqual((src["model_revision"], src["tokenizer_revision"]), ("refs/pr/5", "main"))
        self.assertEqual(set(src), {"model_revision", "tokenizer_revision", "model_commit_sha", "tokenizer_commit_sha",
                                    "tokenizer_class", "use_fast", "use_safetensors"})
        self.assertIsNone(src["use_safetensors"])                     # fake mode loads nothing
        self.assertIn("use_safetensors=None", (res["out"] / "report.md").read_text())

    def test_unk_and_truncation_counts(self):
        out, res = self.run_main("tok")
        m = res["metrics"]
        tid = m["splits"]["test_id"]
        self.assertEqual((tid["unk_tokens"], tid["n_samples_with_unk"]), (2, 1))
        self.assertEqual((m["splits"]["val"]["unk_tokens"], m["splits"]["val"]["n_samples_with_unk"]), (0, 0))
        tok = self.T.ByteTokenizer()
        texts = [r["text"] for r in FIXTURE["test_id"] if r["flow"] in (1, 12)]
        lengths = [len(x) for x in tok(texts, truncation=False)["input_ids"]]
        self.assertEqual(tid["n_truncated_at_max_length"], sum(n > 24 for n in lengths))
        self.assertEqual(tid["max_tokens"], max(lengths))
        self.assertIn("unk_tokens", m["train"])
        _, res = self.run_main("long", "--max-length", "128")
        self.assertEqual(res["metrics"]["splits"]["test_id"]["n_truncated_at_max_length"], 0)

    def test_token_stats_without_unk_id(self):
        class NoUnk:
            def __call__(self, texts, truncation=False, padding=False):
                return {"input_ids": [[5] * len(t) for t in texts]}
        self.assertEqual(self.T.token_stats(NoUnk(), ["ab", "abcd"], 3),
                         {"n_truncated_at_max_length": 1, "max_tokens": 4, "unk_tokens": 0, "n_samples_with_unk": 0})
        self.assertEqual(self.T.token_stats(NoUnk(), [], 3)["max_tokens"], 0)

    def test_sha_helpers(self):
        sha = "a" * 40
        self.assertEqual(self.T.snapshot_sha(f"/c/hub/models--x--y/snapshots/{sha}/spm.model"), sha)
        self.assertIsNone(self.T.snapshot_sha("/c/hub/models--x--y/snapshots/main/spm.model"))
        self.assertIsNone(self.T.snapshot_sha("/somewhere/spm.model"))
        self.assertIsNone(self.T.snapshot_sha(None))
        self.assertIsNone(self.T.sha40("A" * 40))

    def test_real_loader_arguments(self):
        """The hub path is mocked: no network. It must ask for safetensors, the slow tokenizer and the revisions."""
        from types import SimpleNamespace
        from unittest import mock
        import transformers
        sha_m, sha_t = "b" * 40, "c" * 40
        fake_tok = SimpleNamespace(vocab_file=f"/h/models--m/snapshots/{sha_t}/spm.model")
        fake_model = SimpleNamespace(config=SimpleNamespace(_commit_hash=sha_m))
        args = self.T.parse_args(["--model-revision", sha_m, "--tokenizer-revision", "main"])
        with mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=fake_tok) as mt, \
                mock.patch.object(transformers.AutoModelForSequenceClassification, "from_pretrained",
                                  return_value=fake_model) as mm:
            tok, model, name, src = self.T.build_model(args)
        mt.assert_called_once_with("microsoft/mdeberta-v3-base", revision="main", use_fast=False)
        mm.assert_called_once_with("microsoft/mdeberta-v3-base", revision=sha_m, use_safetensors=True, num_labels=2)
        self.assertEqual((src["model_commit_sha"], src["tokenizer_commit_sha"]), (sha_m, sha_t))
        self.assertEqual((src["use_fast"], src["use_safetensors"], src["tokenizer_class"]), (False, True, "SimpleNamespace"))


@unittest.skipUnless(HAVE_TORCH, "torch / transformers not installed in this interpreter")
class TestCompare(unittest.TestCase):
    def test_compare_rule_vs_model(self):
        from nd3 import compare_nd3 as C
        from nd3 import eval_rule as E
        from nd3 import train_mdeberta as T
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            splits = d / "splits"
            splits.mkdir()
            write_splits(splits)
            old, T.ALLOWED_OUTPUT_ROOT = T.ALLOWED_OUTPUT_ROOT, d / "results_nd3"
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    E.main(["--splits-dir", str(splits), "--out-dir", str(d / "results_nd3" / "baseline_rule")])
                    T.main(BASE_ARGS + ["--splits-dir", str(splits), "--output-dir", str(d / "results_nd3" / "m")])
                    c = C.main(["--rule", str(d / "results_nd3" / "baseline_rule" / "baseline_rule.json"),
                                "--mdeberta", str(d / "results_nd3" / "m" / "metrics.json"),
                                "--out-dir", str(d / "results_nd3")])
            finally:
                T.ALLOWED_OUTPUT_ROOT = old
            md = (d / "results_nd3" / "compare_rule_vs_mdeberta.md").read_text()
            js = json.loads((d / "results_nd3" / "compare_rule_vs_mdeberta.json").read_text())
            rule = json.loads((d / "results_nd3" / "baseline_rule" / "baseline_rule.json").read_text())
            model = json.loads((d / "results_nd3" / "m" / "metrics.json").read_text())
        self.assertEqual(js, json.loads(json.dumps(c)))
        self.assertEqual(set(js["splits"]), {"val", "test_id", "test_heldout", "test_tau2"})
        self.assertEqual(set(js["splits"]["test_id"]["overall"]),
                         {"rule primary", "rule score_val_picked", "mdeberta at 0.5", "mdeberta val-picked"})
        self.assertIn("vi_no_diacritics_tag", js["splits"]["val"]["by_lang_detail"])
        self.assertIn("## By lang_detail", md)
        self.assertEqual(js["splits"]["val"]["overall"]["rule primary"]["n"], 8)
        model["splits"]["val"]["sha256"] = "0" * 64
        with self.assertRaises(C.CompareError):
            C.build(rule, model)


if __name__ == "__main__":
    unittest.main()
