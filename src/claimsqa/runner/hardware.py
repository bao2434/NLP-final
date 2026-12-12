"""Accelerator check before any model loads (FR-024c)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class HardwareMismatch(RuntimeError):
    """Exit code 2."""


@dataclass
class HardwareInfo:
    gpu_names: list[str] = field(default_factory=list)
    cuda_version: str | None = None

    @property
    def count(self) -> int:
        return len(self.gpu_names)

    def describe(self) -> str:
        if not self.gpu_names:
            return "no GPU"
        return f"{self.count}x " + ", ".join(sorted(set(self.gpu_names)))

    def as_dict(self) -> dict[str, Any]:
        return {"gpu_names": self.gpu_names, "gpu_count": self.count,
                "cuda_version": self.cuda_version}


def detect() -> HardwareInfo:
    try:
        import torch
    except ImportError:
        return HardwareInfo()
    if not torch.cuda.is_available():
        return HardwareInfo(cuda_version=getattr(torch.version, "cuda", None))
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return HardwareInfo(gpu_names=names, cuda_version=getattr(torch.version, "cuda", None))


def matches(required: str, info: HardwareInfo) -> bool:
    if required == "any":
        return True
    t4 = [n for n in info.gpu_names if "T4" in n]
    if required == "T4x2":
        return len(t4) >= 2
    if required == "T4":
        return len(t4) >= 1
    if required == "P100":
        return any("P100" in n for n in info.gpu_names)
    return False


def check(required: str, allow_mismatch: bool, needs_gpu: bool = True,
          info: HardwareInfo | None = None) -> tuple[HardwareInfo, list[str]]:
    """Return (info, deviations). Raises HardwareMismatch when the requirement is not met."""
    info = info or detect()
    if not needs_gpu or matches(required, info):
        return info, []
    msg = f"required accelerator {required} but found {info.describe()}"
    if allow_mismatch:
        return info, [f"accelerator mismatch allowed by config: {msg}"]
    raise HardwareMismatch(msg + " (set hardware.allow_accelerator_mismatch=true to override)")
