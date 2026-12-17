# -*- coding: utf-8 -*-
"""The public sampling API on top of the ONNX graph."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim import api
from otus_fastsim.models.stub_gauss import rk_cells
from otus_fastsim.schema import SchemaError


def _session(exported_model):
    return api.load_session(exported_model.path)


def test_shapes_and_fields(exported_model):
    result = api.sample([1, -1, 1], [5.0, 10.0, 40.0], [0.0, 0.5, -1.0], [0.0, 1.0, 2.0],
                        n_samples=4, seed=1, session=_session(exported_model))
    assert result.shape == (3, 4)
    assert result.dtype.names == ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")
    assert result["pt_reco"].dtype == np.float32
    assert result["q_reco"].dtype == np.int8
    assert result["flags"].dtype == np.uint8
    assert result["q_reco"][:, 0].tolist() == [1, -1, 1]


def test_default_n_samples(exported_model):
    result = api.sample([1], [10.0], [0.0], [0.0], seed=0, session=_session(exported_model))
    assert result.shape == (1, 1)


def test_seed_reproducibility(exported_model):
    args = ([1, -1], [5.0, 40.0], [0.2, -1.0], [0.0, 3.0])
    session = _session(exported_model)
    a = api.sample(*args, n_samples=3, seed=42, session=session)
    b = api.sample(*args, n_samples=3, seed=42, session=session)
    c = api.sample(*args, n_samples=3, seed=43, session=session)
    for name in a.dtype.names:
        assert np.array_equal(a[name], b[name]), name
    assert not np.array_equal(a["pt_reco"], c["pt_reco"])


def test_noise_ordering_matches_model(exported_model, golden):
    """Recover z through the API and compare against the table formula.

    api.sample draws z = default_rng(seed).standard_normal((n*k, 3)), repeats each
    muon k times and flattens; model r_k = med[cell] + sigma68[cell] * z[:, 0].
    """
    q = np.array([1, -1], dtype=np.int64)
    pt = np.array([8.0, 30.0])
    eta = np.array([0.3, -1.5])
    phi = np.array([0.0, 0.0])
    k = 3
    result = api.sample(q, pt, eta, phi, n_samples=k, seed=11, session=_session(exported_model))

    rng = np.random.default_rng(11)
    z = rng.standard_normal((len(pt) * k, 3)).astype(np.float32)

    cells, _reference = rk_cells(golden)
    cells = sorted(cells, key=lambda c: c["cell"])
    eta_edges = np.asarray(golden["grid"]["eta_edges"])
    pt_edges = np.asarray(golden["grid"]["pt_edges"])
    ie = np.searchsorted(eta_edges, np.abs(eta), side="right") - 1
    ip = np.searchsorted(pt_edges, pt, side="right") - 1
    cell = ie * 5 + ip
    med = np.array([cells[c]["med"] for c in cell])
    sig = np.array([cells[c]["sigma68"] for c in cell])
    expected_rk = np.repeat(med, k) + np.repeat(sig, k) * z[:, 0]

    recovered = np.repeat(pt, k) / result["pt_reco"].reshape(-1) - 1.0
    # pt_reco is float32, so a recovered r_k near zero carries ~1e-8 absolute noise
    assert recovered == pytest.approx(expected_rk.astype(np.float64), rel=1e-4, abs=1e-6)


def test_phi_folded(exported_model):
    result = api.sample([1], [10.0], [0.0], [6.5], seed=0, session=_session(exported_model))
    assert float(result["phi_reco"][0, 0]) == pytest.approx(6.5 - 2.0 * np.pi, abs=1e-6)


def test_out_of_box_warns_but_returns(exported_model):
    with pytest.warns(RuntimeWarning, match="outside the io_v1 validity box"):
        result = api.sample([1, 1, 1], [3.0, 250.0, 10.0], [0.0, 0.0, 2.5],
                            [0.0, 0.0, 0.0], seed=0, session=_session(exported_model))
    flags = result["flags"][:, 0]
    assert int(flags[0]) & 1
    assert int(flags[1]) & 2
    assert int(flags[2]) & 4
    assert np.all(np.isfinite(result["pt_reco"]))


def test_no_warning_inside_box(exported_model):
    with warnings_quiet():
        api.sample([1], [10.0], [0.0], [0.0], seed=0, session=_session(exported_model))


class warnings_quiet:  # noqa: N801 - context helper
    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("error")
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def test_invalid_variant_rejected(exported_model):
    with pytest.raises(SchemaError, match="variant"):
        api.sample([1], [10.0], [0.0], [0.0], variant=1, session=_session(exported_model))


def test_invalid_charge_rejected(exported_model):
    with pytest.raises(SchemaError, match="charge"):
        api.sample([2], [10.0], [0.0], [0.0], session=_session(exported_model))


def test_zero_muons(exported_model):
    result = api.sample([], [], [], [], n_samples=5, seed=0, session=_session(exported_model))
    assert result.shape == (0, 5)


def test_bad_n_samples(exported_model):
    with pytest.raises(ValueError, match="n_samples"):
        api.sample([1], [10.0], [0.0], [0.0], n_samples=0, session=_session(exported_model))
