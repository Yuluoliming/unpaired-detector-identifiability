"""Public API domain contract (release criterion R10).

The calibrated response is valid for muon pT in [3.5, 40] GeV and abs(eta) in
[0, 2.4], boundaries inclusive.  Outside that box the API warns with
DomainWarning and reports in_domain False, or raises DomainError when strict
mode is requested; malformed kinematics raise ValueError.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from dimuon_anchor.api import (
    BOUNDARY_TOLERANCE,
    DOMAIN_ABS_ETA,
    DOMAIN_PT_GEV,
    DomainError,
    DomainWarning,
    load_response,
)

_REPO_ENV = os.environ.get("DIMUON_ANCHOR_REPO")
REPO_ROOT = Path(_REPO_ENV).resolve() if _REPO_ENV else Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "models" / "response_v26.pt"

_IN_DOMAIN_PT = 10.0
_IN_DOMAIN_ETA = 0.2


def _sample(model, pt, eta, phi, charge, **kwargs):
    return model.sample(
        np.asarray(pt, dtype=float),
        np.asarray(eta, dtype=float),
        np.asarray(phi, dtype=float),
        np.asarray(charge, dtype=float),
        rng=0,
        **kwargs,
    )


def _domain_warnings(caught):
    return [item for item in caught if issubclass(item.category, DomainWarning)]


def test_domain_constants_are_the_published_ones():
    assert DOMAIN_PT_GEV == (3.5, 40.0)
    assert DOMAIN_ABS_ETA == 2.4
    assert BOUNDARY_TOLERANCE == 1e-6


def test_domain_exception_hierarchy():
    assert issubclass(DomainWarning, UserWarning)
    assert issubclass(DomainError, ValueError)


def test_inclusive_boundaries_are_in_domain(response):
    """Exactly 3.5 or 40 GeV and exactly abs(eta) = 2.4 are accepted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _sample(
            response,
            [3.5, 40.0, 3.5, 40.0],
            [0.0, 0.0, 2.4, -2.4],
            [0.0] * 4,
            [1.0, -1.0, 1.0, -1.0],
        )
    assert list(np.asarray(result["in_domain"])) == [True, True, True, True]
    assert not _domain_warnings(caught)
    assert np.all(np.isfinite(result["reco_pt"]))
    assert np.all(np.isfinite(result["reco_eta"]))
    assert np.all(np.isfinite(result["reco_phi"]))


def test_boundary_tolerance_absorbs_roundoff(response):
    """Values within 1e-6 of the edge still count as inside the box."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _sample(
            response,
            [3.5 - 5e-7, 40.0 + 5e-7],
            [0.0, 2.4 + 5e-7],
            [0.0, 0.0],
            [1.0, -1.0],
        )
    assert list(np.asarray(result["in_domain"])) == [True, True]
    assert not _domain_warnings(caught)


@pytest.mark.parametrize(
    "pt, eta",
    [
        (3.5 - 1e-3, 0.0),
        (40.0 + 1e-3, 0.0),
        (_IN_DOMAIN_PT, 2.4 + 1e-3),
        (_IN_DOMAIN_PT, -2.4 - 1e-3),
    ],
)
def test_clearly_outside_domain_warns(response, pt, eta):
    with pytest.warns(DomainWarning, match="outside the calibrated response domain"):
        result = _sample(response, [pt], [eta], [0.0], [1.0])
    assert list(np.asarray(result["in_domain"])) == [False]


def test_mixed_batch_flags_only_the_outside_muons(response):
    with pytest.warns(DomainWarning):
        result = _sample(
            response,
            [_IN_DOMAIN_PT, 2.0, 20.0],
            [0.0, 0.0, 2.5],
            [0.0, 0.0, 0.0],
            [1.0, -1.0, 1.0],
        )
    assert list(np.asarray(result["in_domain"])) == [True, False, False]
    # in-domain entries are still sampled and finite
    assert np.all(np.isfinite(result["reco_pt"]))


def test_strict_true_raises_domain_error(response):
    with pytest.raises(DomainError, match="strict=True"):
        _sample(response, [2.0], [0.0], [0.0], [1.0], strict=True)


def test_strict_response_constructed_by_loader():
    if not CKPT.is_file():
        pytest.skip(f"delivered checkpoint not found: {CKPT}")
    response = load_response(path=CKPT, strict=True)
    assert response.strict is True
    with pytest.raises(DomainError):
        _sample(response, [2.0], [0.0], [0.0], [1.0])
    # per-call override downgrades the guard to a warning
    with pytest.warns(DomainWarning):
        _sample(response, [2.0], [0.0], [0.0], [1.0], strict=False)
    # in-domain sampling is unaffected
    result = _sample(response, [_IN_DOMAIN_PT], [_IN_DOMAIN_ETA], [0.0], [1.0])
    assert list(np.asarray(result["in_domain"])) == [True]


@pytest.mark.parametrize("charge", [[0.5], [2.0], [0.0], [-0.0]])
def test_invalid_charge_raises(response, charge):
    with pytest.raises(ValueError, match="charge"):
        _sample(response, [_IN_DOMAIN_PT], [_IN_DOMAIN_ETA], [0.0], charge)


@pytest.mark.parametrize("field", ["pt", "eta", "phi"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_kinematics_raise(response, field, bad):
    arrays = {
        "pt": np.array([_IN_DOMAIN_PT, _IN_DOMAIN_PT]),
        "eta": np.array([_IN_DOMAIN_ETA, _IN_DOMAIN_ETA]),
        "phi": np.array([0.0, 0.0]),
        "charge": np.array([1.0, -1.0]),
    }
    arrays[field][0] = bad
    with pytest.raises(ValueError, match="finite"):
        _sample(response, arrays["pt"], arrays["eta"], arrays["phi"], arrays["charge"])


def test_empty_input_returns_empty_result_without_warning(response):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = response.sample(
            np.array([]), np.array([]), np.array([]), np.array([]), rng=0
        )
    for key in ("reco_pt", "reco_eta", "reco_phi", "in_domain"):
        assert np.asarray(result[key]).shape == (0,)
    assert np.asarray(result["in_domain"]).dtype == bool
    assert not _domain_warnings(caught)


def test_seeded_sampling_is_reproducible(response):
    args = ([_IN_DOMAIN_PT, 20.0], [_IN_DOMAIN_ETA, -0.3], [0.1, 1.2], [1.0, -1.0])
    first = _sample(response, *args)
    second = _sample(response, *args)
    for key in ("reco_pt", "reco_eta", "reco_phi", "in_domain"):
        np.testing.assert_array_equal(first[key], second[key])


def test_delivered_checkpoint_provenance(response):
    assert Path(response.ckpt).name == "response_v26.pt"
    assert response.ckpt_sha256.startswith("b70580667f2d5889")


def test_default_checkpoint_resolves_to_the_repository_copy():
    if not CKPT.is_file():
        pytest.skip(f"delivered checkpoint not found: {CKPT}")
    default = load_response()
    assert Path(default.ckpt).resolve() == CKPT.resolve()
