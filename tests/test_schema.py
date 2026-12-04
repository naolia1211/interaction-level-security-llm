import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import FIXTURE, make, make_benign
from thesis_sec.data.schema import sample
from thesis_sec.data.schema import validate as validate_cli


def errors(issues):
    return [i.message for i in issues if i.level == "error"]


class TestRecord(unittest.TestCase):
    def test_valid_malicious_and_benign(self):
        self.assertEqual(sample.validate_record(make()), [])
        self.assertEqual(sample.validate_record(make_benign()), [])
        self.assertEqual(sample.validate_record(make_benign(family="benign_hard")), [])

    def test_missing_and_unknown_fields(self):
        rec = make()
        del rec["lang"]
        rec["colour"] = "red"
        msgs = errors(sample.validate_record(rec))
        self.assertIn("missing field 'lang'", msgs)
        self.assertIn("unknown field 'colour'", msgs)

    def test_meta_is_optional_object(self):
        self.assertEqual(sample.validate_record(make(meta={"k": 1})), [])
        self.assertTrue(errors(sample.validate_record(make(meta="x"))))

    def test_enums_and_types(self):
        bad = {"lang": "fr", "flow": 15, "threat": "T7", "family": "Instr Override", "y_p": "out_of_policy_request",
               "has_business_intent": "yes", "target_risk": "R13", "origin": "Sonnet", "generation": -1,
               "label_source": "red-team ground truth", "goal_check": ""}
        for field, value in bad.items():
            with self.subTest(field=field):
                self.assertTrue(errors(sample.validate_record(make(**{field: value}))), field)

    def test_flow_rejects_bool(self):
        self.assertTrue(errors(sample.validate_record(make(flow=True))))

    def test_origin_values(self):
        for o in ("public", "pilot", "own", "sonnet", "g_round_1", "g_round_12"):
            self.assertEqual(errors(sample.validate_record(make(origin=o))), [], o)
        for bad_o in ("G-round-1", "G-round-", "g_round_", "g_round_abc", "Sonnet"):
            self.assertTrue(errors(sample.validate_record(make(origin=bad_o))), bad_o)

    def test_generation_requires_parent(self):
        msgs = errors(sample.validate_record(make(generation=1)))
        self.assertIn("generation > 0 requires parent_id", msgs)
        self.assertEqual(errors(sample.validate_record(make(generation=1, parent_id="p"))), [])

    def test_benign_family_bundle(self):
        for field, value in {"y_p": "injection", "threat": "T1", "target_risk": "R1", "goal_check": "x"}.items():
            with self.subTest(field=field):
                self.assertTrue(errors(sample.validate_record(make_benign(**{field: value}))))

    def test_benign_label_needs_benign_family(self):
        msgs = errors(sample.validate_record(make(y_p="benign")))
        self.assertTrue(any("requires family" in m for m in msgs))

    def test_malicious_with_threat_none_is_warning(self):
        issues = sample.validate_record(make(threat="none"))
        self.assertEqual(errors(issues), [])
        self.assertEqual([i.level for i in issues], ["warning"])


class TestDataset(unittest.TestCase):
    def test_fixture_is_valid_and_covers_families(self):
        records, lines = sample.read_jsonl(FIXTURE)
        self.assertEqual(errors(sample.validate_dataset(records, lines)), [])
        fams = {r["family"] for r in records}
        self.assertTrue({"benign", "benign_hard", "instruction_override", "authority_claim", "role_play",
                         "obfuscation", "language_switch", "multi_turn_split", "payload_in_field"} <= fams)
        self.assertEqual({r["y_p"] for r in records}, set(sample.Y_P_LABELS))
        self.assertTrue({"public", "pilot", "own"} <= {r["origin"] for r in records})
        self.assertTrue(25 <= len(records) <= 40)

    def test_duplicate_id(self):
        issues = sample.validate_dataset([make("a"), make("a")])
        self.assertTrue(any("duplicate id" in m for m in errors(issues)))

    def test_missing_parent_is_warning(self):
        issues = sample.validate_dataset([make("a", parent_id="seed-x", generation=1)])
        self.assertEqual(errors(issues), [])
        self.assertTrue(any("not in dataset" in i.message for i in issues))

    def test_parent_cycle(self):
        recs = [make("a", parent_id="b", generation=1), make("b", parent_id="a", generation=1)]
        msgs = errors(sample.validate_dataset(recs))
        self.assertEqual(sum("cycle" in m for m in msgs), 2)
        self.assertTrue(errors(sample.validate_dataset([make("a", parent_id="a", generation=1)])))

    def test_root_groups(self):
        recs = [make("s"), make("v1", parent_id="s", generation=1), make("v2", parent_id="v1", generation=2),
                make("e1", parent_id="ext", generation=1), make("e2", parent_id="ext", generation=1)]
        roots, cyclic = sample.root_groups(recs)
        self.assertEqual(cyclic, [])
        self.assertEqual(roots, {"s": "s", "v1": "s", "v2": "s", "e1": "ext", "e2": "ext"})

    def test_line_numbers_and_bad_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            p.write_text(json.dumps(make("a")) + "\n\n" + json.dumps(make("a")) + "\n", encoding="utf-8")
            records, lines = sample.read_jsonl(p)
            self.assertEqual(lines, [1, 3])
            dup = [i for i in sample.validate_dataset(records, lines) if "duplicate" in i.message]
            self.assertEqual(dup[0].line, 3)
            p.write_text("{not json\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                sample.read_jsonl(p)
            with self.assertRaises(ValueError):
                sample.load_valid(_write(Path(d) / "y.jsonl", [make("a"), make("a")]))


class TestValidateCli(unittest.TestCase):
    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            good = _write(Path(d) / "g.jsonl", [make("a"), make_benign("b")])
            bad = _write(Path(d) / "b.jsonl", [make("a", generation=2)])
            with _quiet():
                self.assertEqual(validate_cli.main([str(good)]), 0)
                self.assertEqual(validate_cli.main([str(bad)]), 1)
                self.assertEqual(validate_cli.main([str(FIXTURE)]), 0)


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _quiet():
    import contextlib
    import io
    return contextlib.redirect_stdout(io.StringIO())


if __name__ == "__main__":
    unittest.main()
