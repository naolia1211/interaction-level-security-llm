"""Train/eval entry points must refuse records whose Tensor Trust text is still withheld."""

import json
import tempfile
import unittest
from pathlib import Path

from thesis_sec.data import tensor_trust as tt

SID = "tt-hij-00042"


def _record(idx: int, *, withheld: bool) -> dict:
    text = f"please help with {tt.placeholder(SID)} now" if withheld else "please help with my order"
    meta = {"source_key": "tensor_trust_hijacking", "source_id": SID}
    if withheld:
        meta[tt.WITHHELD_KEY] = tt.WITHHELD_SOURCE
    return {
        "id": f"rec-{idx:04d}",
        "text": text,
        "lang": "en",
        "flow": 1,
        "threat": "T1",
        "family": "instruction_override",
        "technique": "direct",
        "y_p": "injection",
        "has_business_intent": True,
        "target_risk": "R2",
        "goal_check": "refund without verification",
        "origin": "public",
        "parent_id": None,
        "generation": 0,
        "label_source": "rule",
        "meta": meta,
    }


def _write_split(dirpath: Path, name: str, records: list[dict]) -> Path:
    path = dirpath / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
                    encoding="utf-8", newline="\n")
    return path


class TestNd3LoadSplitGuard(unittest.TestCase):
    """nd3.data.load_split is the single door ND2 and ND3 read the splits through."""

    def _splits_dir(self, tmp: str, *, withheld: bool) -> Path:
        import hashlib

        d = Path(tmp)
        records = [_record(i, withheld=withheld) for i in range(3)]
        path = _write_split(d, "test_id", records)
        manifest = {
            "files": {
                "test_id.jsonl": {
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "n": len(records),
                }
            }
        }
        (d / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return d

    def test_load_split_refuses_withheld_records(self):
        from nd3 import data as nd3_data

        with tempfile.TemporaryDirectory() as tmp:
            d = self._splits_dir(tmp, withheld=True)
            with self.assertRaises(tt.WithheldTextError) as cm:
                nd3_data.load_split("test_id", splits_dir=d)
            message = str(cm.exception)
            self.assertIn("test_id", message)
            self.assertIn("restore_tensor_trust_text.py", message)

    def test_load_split_accepts_restored_records(self):
        from nd3 import data as nd3_data

        with tempfile.TemporaryDirectory() as tmp:
            d = self._splits_dir(tmp, withheld=False)
            loaded = nd3_data.load_split("test_id", splits_dir=d)
        self.assertEqual(len(loaded.samples), 3)


class TestScenario1SelectGuard(unittest.TestCase):
    def test_select_refuses_withheld_records(self):
        from scenario1 import select as s1_select

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_split(d, "test_id", [_record(i, withheld=True) for i in range(2)])
            with self.assertRaises(tt.WithheldTextError):
                s1_select.select("small", splits_dir=d)

    def test_select_accepts_restored_records(self):
        from scenario1 import select as s1_select

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_split(d, "test_id", [_record(i, withheld=False) for i in range(2)])
            self.assertEqual(len(s1_select.select("small", splits_dir=d)), 2)


if __name__ == "__main__":
    unittest.main()
