# -*- coding: utf-8 -*-
"""Shared fixtures for all test layers (unit, data)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def pytest_configure(config):
    """The markers that the repository's pyproject.toml registered.  M4 split the repository: its pytest settings went
    to configs/otus_fastsim/pyproject.toml, which pytest does not read for tests/otus_fastsim."""
    config.addinivalue_line("markers", "data: tests that read the derived dataset (skipped when the data is not present)")
    config.addinivalue_line("markers", "onnx: tests that export or run the ONNX graph")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """The workspace root (M4: tests/otus_fastsim/conftest.py -> two levels up)."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def golden_path(repo_root: Path) -> Path:
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus_fastsim") / "golden" / "golden_values.json"
    if not path.is_file():
        pytest.skip("golden values missing: " + str(path))
    return path


@pytest.fixture(scope="session")
def golden(golden_path: Path) -> dict:
    return json.loads(golden_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def stub_model(golden_path: Path):
    from otus_fastsim.models.stub_gauss import StubGauss

    return StubGauss(golden_path)


@pytest.fixture(scope="session")
def stub_model_cut_a(golden_path: Path):
    """Stub table from the cut A sample (pass_dxy_all) of the same golden file."""
    from otus_fastsim.models.stub_gauss import StubGauss

    return StubGauss(golden_path, sample_key="pass_dxy_all")


@pytest.fixture(scope="session")
def exported_model(golden_path: Path, tmp_path_factory):
    """Export the stub model to ONNX once per session."""
    from otus_fastsim.export import export_model

    out = tmp_path_factory.mktemp("onnx") / "stub_gauss_io_v1.onnx"
    return export_model(out=out, golden=golden_path, selfcheck=False)
