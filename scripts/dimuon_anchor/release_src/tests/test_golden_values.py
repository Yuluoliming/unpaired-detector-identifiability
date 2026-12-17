"""Golden parameter values of the delivered response model (R10).

tests/data/golden_values.json pins core widths, mixture weights, bounded
component means and Cholesky factors for eight fixed (pT, eta, charge) cells,
including both domain edges.  It was generated from the delivered checkpoint
by tests/data/generate_golden_values.py; the comparison tolerance is stored in
the JSON (5e-6 absolute, no relative slack).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

_REPO_ENV = os.environ.get("DIMUON_ANCHOR_REPO")
REPO_ROOT = Path(_REPO_ENV).resolve() if _REPO_ENV else Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "models" / "response_v26.pt"
GOLDEN = Path(__file__).resolve().parent / "data" / "golden_values.json"
DELIVERED_SHA_PREFIX = "b70580667f2d5889"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def payload():
    if not GOLDEN.is_file():
        pytest.skip(f"golden file not found: {GOLDEN}")
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_golden_file_pins_the_delivered_checkpoint(payload):
    if not CKPT.is_file():
        pytest.skip(f"delivered checkpoint not found: {CKPT}")
    assert payload["checkpoint_sha256"].startswith(DELIVERED_SHA_PREFIX)
    assert payload["checkpoint_sha256"] == _sha256(CKPT)
    assert payload["tolerance"]["atol"] == pytest.approx(5e-06)
    assert payload["tolerance"]["rtol"] == 0.0
    cells = payload["cells"]
    assert len(cells) == 8
    assert min(cell["pt"] for cell in cells) == 3.5
    assert max(cell["pt"] for cell in cells) == 40.0
    assert max(abs(cell["eta"]) for cell in cells) >= 2.3


def test_parameter_surface_matches_golden_values(payload, response):
    atol = float(payload["tolerance"]["atol"])
    architecture = payload["architecture"]
    assert response.n_components == architecture["n_components"]
    np.testing.assert_allclose(
        np.asarray(response.scale_ladder, dtype=float),
        np.asarray(architecture["scale_ladder"], dtype=float),
        atol=0.0,
        rtol=1e-12,
    )
    for cell in payload["cells"]:
        label = f"cell pt={cell['pt']} eta={cell['eta']} q={cell['charge']}"
        params = response.params(
            np.array([cell["pt"]], dtype=float),
            np.array([cell["eta"]], dtype=float),
            np.array([cell["charge"]], dtype=float),
        )
        for key in ("core_sigma", "weights", "means", "cholesky"):
            actual = np.asarray(params[key][0], dtype=float)
            stored = np.asarray(cell[key], dtype=float)
            assert actual.shape == stored.shape, f"{label}: {key} shape {actual.shape} != {stored.shape}"
            np.testing.assert_allclose(
                actual, stored, atol=atol, rtol=0.0, err_msg=f"{label}: {key} drifted"
            )
        # structural invariants of the mixture parameterisation
        weights = np.asarray(params["weights"][0], dtype=float)
        assert abs(weights.sum() - 1.0) < 1e-6
        core = np.asarray(params["core_sigma"][0], dtype=float)
        cholesky = np.asarray(params["cholesky"][0], dtype=float)
        ladder = np.asarray(response.scale_ladder, dtype=float)
        diagonal = np.diagonal(cholesky, axis1=1, axis2=2)  # (K, 3)
        np.testing.assert_allclose(diagonal, core[None, :] * ladder[:, None], atol=atol)
        assert np.all(diagonal > 0.0)
