"""The GPU fields every run_meta.json carries (thesis_sec.hardware).

The tests run on a machine without a GPU, so they drive the helper with a stub
instead of the real torch: the point is the shape of the metadata, not the card.
"""
import json
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thesis_sec import hardware  # noqa: E402

KEYS = ("gpu_name", "gpu_memory_total", "driver_version", "cuda_version")


def _torch_stub(*, available, name="NVIDIA A10G", total=24146608128,
                driver="595.112.13", cuda="12.8"):
    """Only the attributes hardware.gpu_metadata() is allowed to touch."""
    props = types.SimpleNamespace(name=name, total_memory=total)
    cuda_mod = types.SimpleNamespace(
        is_available=lambda: available,
        current_device=lambda: 0,
        get_device_properties=lambda _i: props,
        driver_version=driver,
    )
    return types.SimpleNamespace(cuda=cuda_mod, version=types.SimpleNamespace(cuda=cuda))


class GpuMetadata(unittest.TestCase):
    def test_all_four_keys_are_always_present(self):
        for torch in (_torch_stub(available=False), _torch_stub(available=True), None):
            with self.subTest(torch=torch):
                self.assertEqual(tuple(hardware.gpu_metadata(torch=torch)), KEYS)

    def test_without_a_gpu_every_value_is_null(self):
        meta = hardware.gpu_metadata(torch=_torch_stub(available=False))
        self.assertEqual(meta, dict.fromkeys(KEYS))

    def test_without_torch_every_value_is_null(self):
        self.assertEqual(hardware.gpu_metadata(torch=None), dict.fromkeys(KEYS))

    def test_with_a_gpu_the_values_come_from_torch(self):
        meta = hardware.gpu_metadata(torch=_torch_stub(available=True))
        self.assertEqual(meta["gpu_name"], "NVIDIA A10G")
        self.assertEqual(meta["gpu_memory_total"], 24146608128)
        self.assertEqual(meta["driver_version"], "595.112.13")
        self.assertEqual(meta["cuda_version"], "12.8")

    def test_memory_is_the_byte_count_torch_reports(self):
        meta = hardware.gpu_metadata(torch=_torch_stub(available=True, total=23609344000))
        self.assertIsInstance(meta["gpu_memory_total"], int)
        self.assertEqual(meta["gpu_memory_total"], 23609344000)

    def test_a_missing_driver_version_is_null_not_an_error(self):
        torch = _torch_stub(available=True)
        del torch.cuda.driver_version
        meta = hardware.gpu_metadata(torch=torch)
        self.assertIsNone(meta["driver_version"])
        self.assertEqual(meta["gpu_name"], "NVIDIA A10G")

    def test_a_raising_torch_gives_nulls_instead_of_breaking_the_run(self):
        def boom():
            raise RuntimeError("no NVIDIA driver on this host")

        torch = _torch_stub(available=True)
        torch.cuda.is_available = boom
        self.assertEqual(hardware.gpu_metadata(torch=torch), dict.fromkeys(KEYS))

    def test_the_result_is_json_serialisable(self):
        meta = hardware.gpu_metadata(torch=_torch_stub(available=True))
        self.assertEqual(json.loads(json.dumps(meta)), meta)

    def test_the_real_import_works_on_this_machine(self):
        meta = hardware.gpu_metadata()
        self.assertEqual(tuple(meta), KEYS)
        self.assertEqual(json.loads(json.dumps(meta)), meta)


class RunnersRecordIt(unittest.TestCase):
    """Every writer of run_meta.json must put the four keys in."""

    WRITERS = ("nd3/train_mdeberta.py", "nd3/eval_prompt_guard.py", "nd3/eval_feature_clf.py",
               "nd2/incremental.py", "scenario1/pipeline.py", "scenario3/pipeline.py")

    def test_every_writer_calls_the_helper(self):
        for rel in self.WRITERS:
            with self.subTest(file=rel):
                src = (ROOT / rel).read_text(encoding="utf-8")
                self.assertIn("gpu_metadata(", src)


if __name__ == "__main__":
    unittest.main()
