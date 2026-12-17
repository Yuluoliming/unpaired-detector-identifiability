"""Model implementations: the T5 placeholder and the T6 B0 baseline."""
from __future__ import annotations

import importlib

__all__ = ["B0Gauss", "StubGauss", "b0_gauss", "stub_gauss"]


def __getattr__(name: str):
    if name in ("stub_gauss", "StubGauss"):
        module = importlib.import_module(".stub_gauss", __name__)
        return module if name == "stub_gauss" else module.StubGauss
    if name in ("b0_gauss", "B0Gauss"):
        module = importlib.import_module(".b0_gauss", __name__)
        return module if name == "b0_gauss" else module.B0Gauss
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
