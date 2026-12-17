# -*- coding: utf-8 -*-
"""Implementation-correctness tests for the T8a-r3 identity ladder (Y2, R17).

These four properties gate the ladder: a permutation of the input events must
not change any histogram, every per-event quantity must come from the event
that owns the key, the FSR kernel must be an exact identity for x = 1 with
zero angles, and rebuilding a pair at its own mass must be the identity.
"""
import numpy as np
import pytest

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.closure.keyed_rng import GOLDEN, event_key, uniforms
from otus_fastsim.closure.keyedchain import four_array, four_dict, run_chain
from otus_fastsim.closure.pseudo import load_b0
from otus_fastsim.truth.fsr_kernel import STATE_KEYS, FsrKernel
from otus_fastsim.truth.rebuild import (kin_from_muons, mass_of,
                                        muons_from_kinematics,
                                        rebuild_at_mass_4vec)

FIELDS = ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2")


def _toy_pairs(n, seed=20261110, m0=3.0969):
    rng = np.random.default_rng(seed)
    pt1 = rng.uniform(5.0, 15.0, n)
    pt2 = rng.uniform(5.0, 15.0, n)
    eta1 = rng.uniform(-1.0, 1.0, n)
    eta2 = rng.uniform(-1.0, 1.0, n)
    phi1 = rng.uniform(-np.pi, np.pi, n)
    phi2 = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0)
    q1 = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    q2 = -q1
    weight = rng.uniform(0.5, 1.5, n)
    ids = 1000000 + np.arange(n, dtype=np.int64) * 7
    return (pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, weight, event_key(ids),
            four_array(mu1), four_array(mu2))


def _synthetic_kernel(tmp_path, state="jpsi", n=64):
    rng = np.random.default_rng(3)
    key = STATE_KEYS[state]
    arrays = {"%s__onia_bin0_%s" % (key, f): rng.uniform(0.9, 1.0, n).astype(np.float32)
              for f in FIELDS}
    arrays["%s__onia_bin0_weight" % key] = np.ones(n)
    path = tmp_path / "kernel.npz"
    np.savez(path, **arrays)
    return FsrKernel.load(str(path), state=state, variant="nominal")


def test_rebuild_at_own_mass_is_identity():
    n = 200
    pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, w, keys, v1, v2 = _toy_pairs(n)
    mu1 = four_dict(v1)
    mu2 = four_dict(v2)
    p = {k: mu1[k] + mu2[k] for k in ("px", "py", "pz", "e")}
    m_own = mass_of(p)
    r1, r2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m_own)
    for a, b in ((four_array(r1), v1), (four_array(r2), v2)):
        scale = np.maximum(np.abs(b).max(axis=1), 1e-12)
        assert np.max(np.abs(a - b) / scale[:, None]) < 1e-12
    m_after = mass_of({k: r1[k] + r2[k] for k in ("px", "py", "pz", "e")})
    assert np.max(np.abs(m_after - m_own)) < 1e-12


def test_kernel_roundtrip_is_exact_identity(tmp_path):
    kern = _synthetic_kernel(tmp_path)
    n = 300
    *_, v1, v2 = _toy_pairs(n)
    entries = np.zeros((n, 6))
    entries[:, 0] = 1.0
    entries[:, 3] = 1.0
    r1, r2 = kern.apply_entries(v1, v2, entries)
    assert np.max(np.abs(r1 - v1)) <= 1e-12
    assert np.max(np.abs(r2 - v2)) <= 1e-12


def test_permutation_invariance():
    n = 220
    pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, w, keys, v1, v2 = _toy_pairs(n)
    model = load_b0()
    base = dict(region="jpsi", n_os=2, model=model)
    acc_a, _ = run_chain(mu1=four_dict(v1), mu2=four_dict(v2), q1=q1, q2=q2,
                         weight=w, keys=keys, **base)
    for seed in (11, 12, 13):
        perm = np.random.default_rng(seed).permutation(n)
        acc_b, _ = run_chain(mu1=four_dict(v1[perm]), mu2=four_dict(v2[perm]),
                             q1=q1[perm], q2=q2[perm], weight=w[perm],
                             keys=keys[perm], **base)
        assert np.array_equal(acc_a.histogram(), acc_b.histogram())
        assert np.array_equal(acc_a.sumw2_histogram(), acc_b.sumw2_histogram())


def test_per_event_alignment():
    n = 240
    pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, w, keys, v1, v2 = _toy_pairs(n)
    model = load_b0()
    seen = {}

    def sample(opt, skey, rep):
        u = uniforms(skey, rep, "kernel", 1)[:, 0]
        ent = np.zeros((skey.size, 6))
        ent[:, 0] = 0.80 + 0.10 * u
        ent[:, 3] = 0.80 + 0.10 * u
        seen[(rep, int(skey[0]))] = ent[0].copy()
        return ent, 0

    kernel = {"mode": "redraw", "sample": sample,
              "apply": lambda a, b, e: (a, b)}
    acc, diag = run_chain(mu1=four_dict(v1), mu2=four_dict(v2), q1=q1, q2=q2,
                          weight=w, keys=keys, region="jpsi", n_os=2,
                          model=model, kernel=kernel, collect_entries=True)
    assert diag["n_entries"] > 0
    order = np.argsort(keys, kind="stable")
    don_pt1 = kin_from_muons(four_dict(v1))["pt"][order]
    for row in diag["entries"]:
        widx = row["world_index"]
        assert row["q1"].tolist() == q1[order].tolist()
        assert np.allclose(row["truth_pt1"], don_pt1, rtol=0, atol=0)
        assert np.allclose(row["rep_weight"], w[order] / 2.0, rtol=0, atol=0)
        assert np.allclose(q1[widx], row["q1"])
    for (rep, sk0), ent0 in seen.items():
        m = keys == sk0
        if not np.any(m):
            continue
        k0 = int(keys[m][0])
        ref, _ = sample(None, np.array([k0], dtype=np.uint64), rep)
        assert np.array_equal(ent0, ref[0])


def test_grid_outside_is_dropped_never_clipped():
    pt1 = np.array([250.0, 10.0, 10.0])
    eta1 = np.array([0.0, 2.6, 0.5])
    pt2 = np.array([250.0, 10.0, 10.0])
    eta2 = np.array([0.0, 2.6, 0.5])
    phi1 = np.array([0.0, 0.0, 0.3])
    phi2 = np.array([np.pi, np.pi, 2.5])
    cells = cellgrid.assign(pt1, eta1, pt2, eta2)
    assert cells["valid"].tolist() == [False, False, True]
    v1 = four_array(muons_from_kinematics(pt1, eta1, phi1))
    v2 = four_array(muons_from_kinematics(pt2, eta2, phi2))
    keys = event_key(np.array([11, 12, 13]))
    model = load_b0()
    kw = dict(region="jpsi", n_os=2, model=model)
    acc_all, diag_all = run_chain(mu1=four_dict(v1), mu2=four_dict(v2),
                                  q1=np.ones(3), q2=-np.ones(3),
                                  weight=np.ones(3), keys=keys, **kw)
    acc_in, diag_in = run_chain(mu1=four_dict(v1[2:]), mu2=four_dict(v2[2:]),
                                q1=np.ones(1), q2=-np.ones(1),
                                weight=np.ones(1), keys=keys[2:], **kw)
    assert np.array_equal(acc_all.histogram(), acc_in.histogram())
    assert diag_all["n_entries"] == diag_in["n_entries"]

def test_sparse_matrix_columns_are_cell_offsets():
    """Sparse triplets must be reshapeable to (N_CELLS, nbins); regression for a
    missing cell offset that silently stacked every cell into row 0."""
    from otus_fastsim.anchors import fit as anchorfit

    rng = np.random.default_rng(20261110)
    n = 400
    pt1 = rng.uniform(4.0, 20.0, n)
    pt2 = rng.uniform(4.0, 20.0, n)
    eta1 = rng.uniform(-2.0, 2.0, n)
    eta2 = rng.uniform(-2.0, 2.0, n)
    phi1 = rng.uniform(-np.pi, np.pi, n)
    phi2 = rng.uniform(-np.pi, np.pi, n)
    keys = event_key(np.arange(n, dtype=np.int64))
    lo, hi, bw = anchorfit.WINDOWS["jpsi"]
    edges = np.linspace(lo, hi, int(round((hi - lo) / bw)) + 1)
    nb = edges.size - 1
    acc, diag = run_chain(pt1=pt1, eta1=eta1, phi1=phi1, pt2=pt2, eta2=eta2,
                          phi2=phi2, q1=np.ones(n), q2=-np.ones(n),
                          weight=np.ones(n), keys=keys, region="jpsi", n_os=3,
                          model=load_b0(), mass=3.0969, accept=True, chunk=1000,
                          coarse_edges=edges)
    cols = diag["matrix_cols"]
    assert cols.size > 0
    assert cols.min() >= 0
    assert int(cols.max()) < cellgrid.N_CELLS * nb
    hist = np.bincount(cols, weights=diag["matrix_w"],
                       minlength=cellgrid.N_CELLS * nb).reshape(cellgrid.N_CELLS, nb)
    assert np.allclose(hist, acc.histogram(), rtol=1e-6, atol=1e-9)
