"""The GPU a run used, for run_meta.json.

Until now run_meta.json recorded only `device: cuda`, so a finished run could not
say which card produced it: the thesis had to cite an nvidia-smi screenshot taken
on a different day. gpu_metadata() closes that gap with four fields that come from
torch itself, so no external command is run.

Every field is None when there is no GPU, when torch is missing, or when torch
raises: recording the hardware must never be able to stop a run.
"""
from __future__ import annotations

from typing import Any, Optional

KEYS = ("gpu_name", "gpu_memory_total", "driver_version", "cuda_version")

_UNSET = object()


def _import_torch() -> Optional[Any]:
    try:
        import torch  # noqa: PLC0415  (optional: scenario1 runs without torch)
    except Exception:
        return None
    return torch


def gpu_metadata(*, torch: Any = _UNSET) -> dict[str, Optional[object]]:
    """{gpu_name, gpu_memory_total, driver_version, cuda_version} of the current GPU.

    gpu_memory_total is the byte count torch reports for the device. Pass `torch`
    to drive the function with a stub; by default it imports torch itself and
    returns all-None when there is none.
    """
    meta: dict[str, Optional[object]] = dict.fromkeys(KEYS)
    if torch is _UNSET:
        torch = _import_torch()
    if torch is None:
        return meta
    try:
        if not torch.cuda.is_available():
            return meta
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        meta["gpu_name"] = props.name
        meta["gpu_memory_total"] = int(props.total_memory)
        driver = getattr(torch.cuda, "driver_version", None)
        meta["driver_version"] = str(driver) if driver is not None else None
        cuda = getattr(getattr(torch, "version", None), "cuda", None)
        meta["cuda_version"] = str(cuda) if cuda is not None else None
    except Exception:
        return dict.fromkeys(KEYS)
    return meta
