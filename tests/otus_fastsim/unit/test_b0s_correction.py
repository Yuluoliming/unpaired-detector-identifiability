# -*- coding: utf-8 -*-
"""Correction layer on B0sContWidth: identity at theta = 0 and the single-muon known answers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from otus_fastsim.models.b0s_contwidth import B0sContWidth, load_arrays, load_metadata
from otus_fastsim.models.b0s_correction import (
    DEFAULT_ETA_EDGES,
    PARAMETER_NAMES,
    B0sCorrection,
    Theta,
    corrected_residual,
    eta_group,
)


@pytest.fixture(scope="module")
def kernel(repo_root):
    table = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0s_contwidth_v1.npz"
    metadata = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0s_contwidth_v1.json"
    if not (table.is_file() and metadata.is_file()):
        pytest.skip("B0s artifacts missing (artifacts/b0s_contwidth_v1.npz, .json)")
    return B0sContWidth(load_arrays(table), load_metadata(metadata)).eval()


def _random_batch(n, seed, pt_lo=3.0, pt_hi=260.0, eta_max=2.55):
    rng = np.random.default_rng(seed)
    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
    pt = np.exp(rng.uniform(np.log(pt_lo), np.log(pt_hi), n)).astype(np.float32)
    eta = rng.uniform(-eta_max, eta_max, n).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
    z = rng.standard_normal((n, 3)).astype(np.float32)
    return q, pt, eta, phi, z


def _tensors(*values):
    return tuple(torch.as_tensor(v) for v in values)


def _parts(layer, q, pt, eta, phi, z):
    """(r, r_c, r') as float64 numpy arrays for the draw u = Phi(z[:, 0])."""
    tq, tpt, teta, tphi, tz = _tensors(q, pt, eta, phi, z)
    with torch.no_grad():
        u = layer.kernel.uniform(tz)[:, 0]
        r, center = layer.parts(tq, tpt, teta, tphi, u)
        out = layer.correct(r, center, tq, tpt, teta, tphi)
    return r.numpy(), center.numpy(), out.numpy()


def _group_ref(eta, edges):
    """Independent |eta| group: -1 beyond the last edge."""
    a = np.abs(eta.astype(np.float64))
    g = np.full(a.shape, -1, dtype=np.int64)
    for k in range(len(edges) - 1):
        g[(a >= edges[k]) & (a < edges[k + 1])] = k
    return g


# ------------------------------------------------------------------- parameters
def test_theta_defaults_and_broadcast():
    theta = Theta()
    assert theta.n_groups == 2
    assert tuple(theta.eta_edges) == DEFAULT_ETA_EDGES
    assert theta.is_zero()
    theta = Theta((0.0, 0.9, 1.2, 2.4), a=1e-3, kappa=[0.01, 0.02, 0.03])
    assert theta.n_groups == 3
    assert np.array_equal(theta.a, np.full(3, 1e-3))
    assert np.array_equal(theta.kappa, np.array([0.01, 0.02, 0.03]))
    assert not theta.is_zero()


def test_theta_round_trip():
    theta = Theta(a=[1e-3, -2e-3], kappa=[0.05, -0.02], c=[3e-4, 0.0], s=[0.0, 1e-4], d=1e-3)
    again = Theta.from_dict(json.loads(json.dumps(theta.to_dict())))
    assert np.array_equal(again.eta_edges, theta.eta_edges)
    for name in PARAMETER_NAMES:
        assert np.array_equal(getattr(again, name), getattr(theta, name))


@pytest.mark.parametrize("kwargs", [
    {"eta_edges": (0.1, 1.2, 2.4)},
    {"eta_edges": (0.0, 1.2, 1.2)},
    {"eta_edges": (0.0,)},
    {"kappa": -1.0},
    {"kappa": [0.0, -1.5]},
    {"a": float("nan")},
    {"c": [0.0, 0.0, 0.0]},
    {"d": float("inf")},
])
def test_theta_rejects_bad_input(kwargs):
    kwargs = dict(kwargs)
    edges = kwargs.pop("eta_edges", DEFAULT_ETA_EDGES)
    with pytest.raises(ValueError):
        Theta(edges, **kwargs)


def test_eta_group_edges():
    edges = (0.0, 1.2, 2.4)
    x = np.array([0.0, 1.1999999, 1.2, 2.3999999, 2.4, 3.0])
    assert eta_group(x, edges).tolist() == [0, 0, 1, 1, -1, -1]
    q, pt, eta, phi, z = _random_batch(100000, 20261117)
    assert np.array_equal(eta_group(np.abs(eta.astype(np.float64)), edges), _group_ref(eta, edges))


# --------------------------------------------------------------------- identity
def test_zero_theta_is_the_kernel(kernel):
    layer = B0sCorrection(kernel).eval()
    q, pt, eta, phi, z = _random_batch(300000, 20261118)
    z[:2000, 0] = np.linspace(-7.0, 7.0, 2000).astype(np.float32)
    eta[2000] = np.float32(1.2)
    eta[2001] = np.float32(-2.4)
    args = _tensors(q, pt, eta, phi, z)
    with torch.no_grad():
        left = layer(*args)
        right = kernel(*args)
        rk_layer = layer.sample_rk(*args)
        rk_kernel = kernel.sample_rk(*args)
    assert torch.equal(rk_layer, rk_kernel)
    for name in ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags"):
        assert left[name].dtype == right[name].dtype
        assert torch.equal(left[name], right[name])


def test_center_is_the_median_draw(kernel):
    layer = B0sCorrection(kernel, Theta(a=1e-3, kappa=0.05, c=3e-4, s=-2e-4, d=1e-3)).eval()
    q, pt, eta, phi, z = _random_batch(50000, 20261119)
    z[:, 0] = 0.0
    r, center, _out = _parts(layer, q, pt, eta, phi, z)
    assert np.array_equal(r, center)


# ---------------------------------------------------------------- known answers
def test_scale_shifts_the_residual(kernel):
    theta = Theta(a=[1e-3, -4e-4])
    layer = B0sCorrection(kernel, theta).eval()
    q, pt, eta, phi, z = _random_batch(200000, 20261120)
    r, _center, out = _parts(layer, q, pt, eta, phi, z)
    group = _group_ref(eta, DEFAULT_ETA_EDGES)
    expected = np.where(group == 0, 1e-3, np.where(group == 1, -4e-4, 0.0))
    assert np.max(np.abs((out - r) - expected)) <= 1e-15
    assert np.array_equal(out[group < 0], r[group < 0])
    assert (group < 0).sum() > 0


def test_kappa_stretches_about_the_center(kernel):
    theta = Theta(kappa=[0.05, -0.2])
    layer = B0sCorrection(kernel, theta).eval()
    q, pt, eta, phi, z = _random_batch(200000, 20261121)
    z[:2000, 0] = np.linspace(-7.0, 7.0, 2000).astype(np.float32)
    r, center, out = _parts(layer, q, pt, eta, phi, z)
    group = _group_ref(eta, DEFAULT_ETA_EDGES)
    factor = np.where(group == 0, 1.05, np.where(group == 1, 0.8, 1.0))
    scale = np.maximum(np.abs(r - center), 1.0)
    assert np.max(np.abs((out - center) - factor * (r - center)) / scale) <= 1e-14
    assert np.array_equal(out[group < 0], r[group < 0])


def test_kappa_scales_every_quantile_width(kernel):
    kappa = 0.05
    layer = B0sCorrection(kernel, Theta(kappa=kappa, a=2e-4)).eval()
    n = 200000
    rng = np.random.default_rng(20261122)
    q = np.full(n, 1, dtype=np.int8)
    pt = np.full(n, 41.5, dtype=np.float32)
    eta = np.full(n, 0.37, dtype=np.float32)
    phi = np.full(n, 0.9, dtype=np.float32)
    z = rng.standard_normal((n, 3)).astype(np.float32)
    r, center, out = _parts(layer, q, pt, eta, phi, z)
    assert np.ptp(center) == 0.0
    for lo, hi in ((0.16, 0.84), (0.025, 0.975), (0.0005, 0.9995)):
        w0 = np.quantile(r, hi) - np.quantile(r, lo)
        w1 = np.quantile(out, hi) - np.quantile(out, lo)
        assert abs(w1 / w0 - (1.0 + kappa)) <= 1e-10
    assert abs((np.median(out) - np.median(r)) - (2e-4 + kappa * (np.median(r) - center[0]))) <= 1e-15


def test_map_correction(kernel):
    theta = Theta(c=[3e-4, -1e-3], s=[-2e-4, 5e-4], d=[1e-3, 2e-3])
    layer = B0sCorrection(kernel, theta).eval()
    q, pt, eta, phi, z = _random_batch(200000, 20261123)
    r, _center, out = _parts(layer, q, pt, eta, phi, z)
    group = _group_ref(eta, DEFAULT_ETA_EDGES)
    inside = group >= 0
    g = np.where(inside, group, 0)
    phid = phi.astype(np.float64)
    d_map = np.where(inside, theta.c[g] * np.cos(phid) + theta.s[g] * np.sin(phid) + theta.d[g], 0.0)
    expected = q.astype(np.float64) * (pt.astype(np.float64) / 45.0) * d_map
    assert np.max(np.abs((out - r) - expected)) <= 1e-14
    assert np.array_equal(out[~inside], r[~inside])


def test_map_correction_flips_with_charge_and_grows_with_pt(kernel):
    layer = B0sCorrection(kernel, Theta(c=3e-4, s=1e-4, d=1e-3)).eval()
    q = np.array([1, -1, 1], dtype=np.int8)
    pt = np.array([20.0, 20.0, 40.0], dtype=np.float32)
    eta = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    phi = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    z = np.zeros((3, 3), dtype=np.float32)
    r, _center, out = _parts(layer, q, pt, eta, phi, z)
    shift = out - r
    assert shift[0] != 0.0
    assert shift[1] == pytest.approx(-shift[0], rel=1e-12)
    assert shift[2] == pytest.approx(2.0 * shift[0], rel=1e-12)


def test_numpy_definition_matches_torch(kernel):
    theta = Theta((0.0, 0.9, 1.2, 2.1, 2.4), a=[1e-3, -2e-4, 5e-4, 0.0], kappa=[0.05, 0.02, -0.05, 0.1],
                  c=[3e-4, 0.0, -1e-3, 2e-3], s=[0.0, 1e-4, 5e-4, -1e-3], d=[1e-3, -1e-3, 0.0, 2e-3])
    layer = B0sCorrection(kernel, theta).eval()
    q, pt, eta, phi, z = _random_batch(300000, 20261124)
    eta[:5] = np.array([0.9, -1.2, 2.1, 2.4, -2.4], dtype=np.float32)
    r, center, out = _parts(layer, q, pt, eta, phi, z)
    expected = corrected_residual(r, center, q, pt, eta, phi, theta)
    assert expected.dtype == np.float64
    assert np.max(np.abs(out - expected)) <= 1e-14
    tq, tpt, teta, tphi, tz = _tensors(q, pt, eta, phi, z)
    with torch.no_grad():
        again = layer.sample_rk(tq, tpt, teta, tphi, tz).numpy()
    assert np.array_equal(again, out)


def test_set_theta_replaces_the_parameters(kernel):
    layer = B0sCorrection(kernel, Theta(a=1e-3)).eval()
    q, pt, eta, phi, z = _random_batch(20000, 20261125)
    args = _tensors(q, pt, eta, phi, z)
    with torch.no_grad():
        shifted = layer.sample_rk(*args)
        layer.set_theta(Theta((0.0, 0.5, 2.4)))
        back = layer.sample_rk(*args)
        plain = kernel.sample_rk(*args)
    assert layer.n_groups == 2 and layer.theta.is_zero()
    assert torch.equal(back, plain)
    assert not torch.equal(shifted, plain)


# ------------------------------------------------------------------------ pairs
def test_pair_mass_scale_moves_it_and_d_does_not(kernel):
    """Back-to-back opposite-sign pair at the median draw: A moves the mass by about -A, d cancels."""
    q = np.array([1, -1], dtype=np.int8)
    pt = np.array([45.0, 45.0], dtype=np.float32)
    eta = np.array([0.3, -0.3], dtype=np.float32)
    phi = np.array([0.4, 0.4 - np.pi], dtype=np.float32)
    z = np.zeros((2, 3), dtype=np.float32)

    def mass_ratio(theta):
        layer = B0sCorrection(kernel, theta).eval()
        r, _center, out = _parts(layer, q, pt, eta, phi, z)
        return float(np.sqrt((1.0 + r[0]) * (1.0 + r[1]) / ((1.0 + out[0]) * (1.0 + out[1]))))

    by_a = mass_ratio(Theta(a=1e-3)) - 1.0
    by_d = mass_ratio(Theta(d=1e-3)) - 1.0
    assert by_a == pytest.approx(-1e-3, rel=0.02)
    assert abs(by_d) < 0.02 * abs(by_a)


# ---------------------------------------------------------------------- forward
def test_forward_io_v1_and_invalid_flag(kernel):
    layer = B0sCorrection(kernel, Theta(a=[1e-3, -2.5])).eval()
    q = torch.tensor([1, -1, 1], dtype=torch.int8)
    pt = torch.tensor([20.0, 50.0, 30.0], dtype=torch.float32)
    eta = torch.tensor([0.5, -0.8, 1.8], dtype=torch.float32)
    phi = torch.tensor([0.0, 0.7, -2.0], dtype=torch.float32)
    z = torch.zeros(3, 3, dtype=torch.float32)
    with torch.no_grad():
        out = layer(q, pt, eta, phi, z)
        ref = kernel(q, pt, eta, phi, z)
        r_new = layer.sample_rk(q, pt, eta, phi, z)
    assert set(out) == {"pt_reco", "eta_reco", "phi_reco", "q_reco", "flags"}
    assert out["pt_reco"].dtype == torch.float32
    assert out["q_reco"].dtype == torch.int8
    assert out["flags"].dtype == torch.uint8
    expected = (pt[:2].to(torch.float64) / (1.0 + r_new[:2])).to(torch.float32)
    assert torch.equal(out["pt_reco"][:2], expected)
    assert out["flags"][0].item() & 8 == 0
    assert out["pt_reco"][2].item() == 0.0
    assert out["flags"][2].item() & 8 == 8
    assert torch.equal(out["eta_reco"], ref["eta_reco"])
    assert torch.equal(out["phi_reco"], ref["phi_reco"])
    assert torch.equal(out["q_reco"], ref["q_reco"])


def test_metadata(kernel):
    theta = Theta(a=1e-3, kappa=0.05)
    layer = B0sCorrection(kernel, theta)
    metadata = layer.metadata()
    assert metadata["model_id"] == "b0s_correction"
    assert metadata["kernel_model_id"] == "b0s_contwidth"
    assert metadata["arrays_sha256"] == kernel.metadata()["arrays_sha256"]
    assert json.loads(metadata["theta"]) == theta.to_dict()


def test_wrong_types_are_rejected(kernel):
    with pytest.raises(TypeError):
        B0sCorrection(object())
    with pytest.raises(TypeError):
        B0sCorrection(kernel, {"a": 0.0})
