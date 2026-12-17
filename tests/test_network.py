# -*- coding: utf-8 -*-
"""Known answers of otus_analysis.network against the stored results of the probes it replaces (CPU only).

    A1  prior term x^T P x of the stored fields: sp_data.json (scale prior old and wide), nt_data.json (old)
    A2  functionals A x against the stored "est": sp_data.json (48 rows), nt_data.json (40 rows)
    A3  sp_prior.json KP1 to KP5, and the prior sd of the 48 functionals (sp_prior.json, sp_data.json, nt_data.json)
    A4  the lever-arm map against the measured maps (nt_ka.json KN1), lookups at the map's nodes, the split factor
        of nt_split_check.json, the pool statistics of the Z chain (nt_ka.json, pool Z)
    A5  the held-out interpolation fit "Jpsi|rule, SS all", variant N (ni_fit_results.json), from ni_data.npz and the
        templates of ni_Jpsi.npz
    A6  the strength picked from the stored scan (nj_data_run.json)
plus synthetic known answers for the helpers, the grid, pool_mass and the Gauss-Newton (linear rows: one step is the
closed form).  Every test that needs a file skips with the reason when the file is missing; every stored answer is
pinned by its sha256 (JSON: of the text with CRLF turned into LF; npz: of the bytes).
Tolerance: 1e-9 relative unless written otherwise; the measured largest difference is printed (pytest -s).
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from otus_analysis import paths  # noqa: E402
from otus_analysis.network import direction, grid, helpers, interp, prior, solver  # noqa: E402
from otus_analysis.taskkit.taskkit import sha256_file  # noqa: E402

DEVICE = "cpu"
REL = 1e-9
SP = ("probes", "2026-12-04_scale_prior")
NT = ("probes", "2026-12-04_network_step2_direction_term")
FD = ("probes", "2026-12-04_fullsim_direction_curvature")
NI = ("probes", "2026-12-04_network_interpolation")
NJ = ("probes", "2026-12-03_network_joint")
PHI_CACHE = ("phi_network_cache",)
NI_CACHE = ("interpolation_cache",)
SHA = {   # LF-normalised for .json, raw bytes for .npz
    "sp_data.json": "241b4c8d24ff57ab9cf8c9a9ceb15aa1a432b2e7e15ad1dc99f8c9f9b9d32758",
    "sp_fields.npz": "d959b6e50a0960c7f27c8f08409e3caf20dc9c4927d84b5e7eeae2f5e793efe6",
    "sp_prior.json": "979ae0c05491ad7a6cdbe142a9ca10b578b0424cd4adbefc68f41493350d35da",
    "nt_data.json": "2a90a72d94624ff1c42d9e87931ed486dec437916d0e3c963c9d4b0a6bf23f11",
    "nt_fields.npz": "c624e13a27a580cf74bd86f186e3e77cd301b20f8dd8a7222af5147c61b5521b",
    "lever_arm_map.json": "908cc61f5fe5083be4262de1d800b45d59f5f6e44d4e5e83201ab757077e448d",
    "fd_measure_maps.npz": "5477d7468491142b7b1ee209e991b372fdefc1897bc20e91035bc220a754da1b",
    "fd_measure.json": "e5914be2a4cf71c59c31f2b4b2f646609b51a15c4c544b713fd084d7bc57f70e",
    "nt_split_check.json": "f0301be8479c73c3791753269d99e870ce1e56e081673ac44cdef9c34f58e6a6",
    "nt_ka.json": "4759f2cca8dc54bbc3058a5e65dffa3053ef28d32ab3b9492cd000c262754397",
    "ni_fit_results.json": "2ad1d5a2b0758f51740b4b3256a9c7720fd5a41b2846415e142ae1d9a7ad06ca",
    "ni_data.npz": "7bc41c61cd32eb191f01b3ada4220d033268a33f351dccb457ee820a47b5241c",
    "ni_Jpsi.npz": "0625c03e678b676ffb5401b7b5d97fae5a46c093abd04e7ff37cb31d7443cfa4",
    "z_chain_s1.npz": "285277749b5e7cea8840a8c527e152a4bbb8d7577019826288ae814fa3b7f545",
    "nj_data_run.json": "0a7e29bffe364d5a8b90a8d80bc9225d9f9a172f0a6d5ed0c24080f835e0e9a1",
}


# ------------------------------------------------------------------------------------------------ plumbing
def _file(where, name):
    """Path of a stored file; skips the test if it is missing; fails if its sha256 is not the recorded one."""
    p = paths.loc(where[0], *where[1:], name)
    if not os.path.exists(p):
        pytest.skip("input missing: {}".format(p))
    if name.endswith(".json"):
        with open(p, "rb") as f:
            got = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    else:
        got = sha256_file(p)
    assert got == SHA[name], "{} is not the recorded file (sha256 {})".format(p, got)
    return p


def _json(where, name):
    with open(_file(where, name), encoding="utf-8") as f:
        return json.load(f)


def _rel(a, b):
    """Largest |a - b| / |b| (|a - b| where b is 0)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    return float(np.max(np.where(b != 0, d / np.where(b != 0, np.abs(b), 1.0), d)))


def _say(tag, text):
    print("\n[{}] {}".format(tag, text))


@pytest.fixture(scope="module")
def priors():
    """The prior of step two at ell = 0.25: the old scale prior and the wide one (numpy, built once)."""
    return {"old": prior.prior_matrix(0.25, "old"), "wide": prior.prior_matrix(0.25, "wide")}


@pytest.fixture(scope="module")
def prior_sds(priors):
    """Prior sd of the 48 functionals under each prior (the 40 of step two are the first 40)."""
    A = prior.functionals(extended=True)
    return {k: prior.prior_sd(P, A) for k, P in priors.items()}


# ------------------------------------------------------------------------------------------------ A1, A2
def _runs():
    """(label, run record, field vector, prior kind, number of functionals) of every stored run."""
    out = []
    sp = _json(SP, "sp_data.json")["runs"]
    fs = np.load(_file(SP, "sp_fields.npz"))
    for name, r in sp.items():
        out.append(("sp " + name, r, fs[name.replace(".", "p")], "old" if name.startswith("old") else "wide", 48))
    nt = _json(NT, "nt_data.json")["runs"]
    fn = np.load(_file(NT, "nt_fields.npz"))
    for name, r in nt.items():
        out.append(("nt " + name, r, fn[name.replace(".", "p")], "old", 40))
    return out


def test_a1_prior_term(priors):
    runs = _runs()
    worst = {}
    for label, r, x, kind, _ in runs:
        got = prior.quadratic(priors[kind], x)
        worst[label] = abs(got - r["prior_term"]) / abs(r["prior_term"])
        if label == "sp wide_n2.0":
            _say("A1", "sp wide_n2.0: {!r} against the stored {!r}".format(got, r["prior_term"]))
    _say("A1", "{} runs; largest relative difference {:.3e} ({})".format(len(worst), max(worst.values()), max(worst, key=worst.get)))
    assert max(worst.values()) < REL


def test_a2_functionals():
    A = prior.functionals(extended=True)
    worst_rel, worst_sd = 0.0, 0.0
    for label, r, x, _, nf in _runs():
        est = A[:nf] @ np.asarray(x, dtype=np.float64)
        st, sd = np.array(r["est"]), np.array(r["sd"])
        assert est.size == st.size == nf
        d = np.abs(est - st)
        worst_sd = max(worst_sd, float(np.max(d / np.maximum(np.abs(st), sd))))
        worst_rel = max(worst_rel, _rel(est, st))
    _say("A2", "14 runs x 40 or 48 functionals: largest |diff| / max(|est|, sd) {:.3e}; largest |diff| / |est| {:.3e}".format(worst_sd, worst_rel))
    assert worst_sd < REL


# ------------------------------------------------------------------------------------------------ A3
def test_a3_kp1_to_kp5(priors):
    ka = _json(SP, "sp_prior.json")["known_answers"]
    Po, Pn = priors["old"], priors["wide"]
    back = prior.prior_matrix(0.25, "wide", widths=prior.old_widths(0.25))
    kp1 = float(np.abs(back - Po).max() / np.abs(Po).max())
    del back
    rng = np.random.default_rng(20261841)
    kp2 = 0.0
    for _ in range(5):
        e = rng.normal(0.0, 1e-3, (grid.NE_FINE, grid.NP_FINE))
        e -= e.mean(axis=1, keepdims=True)
        x = np.zeros(grid.NU)
        x[:grid.NG] = e.reshape(-1)
        a, b = float(x @ (Po @ x)), float(x @ (Pn @ x))
        kp2 = max(kp2, abs(a - b) / a)
    s_l, s_s = prior.rule_widths(0.25)
    kp3 = 0.0
    for _ in range(5):
        m = rng.normal(0.0, 1e-3, grid.NE_FINE)
        x = np.zeros(grid.NU)
        x[:grid.NG] = np.repeat(m, grid.NP_FINE)
        want = float((m.reshape(8, 6).mean(axis=1) ** 2).sum() / s_l ** 2 + (np.diff(m) ** 2).sum() / s_s ** 2)
        kp3 = max(kp3, abs(float(x @ (Pn @ x)) - want) / want)
    kp4 = bool(np.array_equal(Pn[grid.NG:, :], Po[grid.NG:, :]) and np.array_equal(Pn[:, grid.NG:], Po[:, grid.NG:]))
    np.linalg.cholesky(Pn)                                   # KP5: raises if P is not positive definite
    _say("A3", "KP1 {:.3e} (stored {:.3e}); KP2 {:.3e} (stored {:.3e}); KP3 {:.3e} (stored {:.3e}); KP4 {}; KP5 Cholesky done".format(
        kp1, ka["KP1"]["largest_relative_difference"], kp2, ka["KP2"]["largest_relative_difference"], kp3,
        ka["KP3"]["largest_relative_difference"], kp4))
    assert kp1 < 1e-9 and kp2 < 1e-10 and kp3 < 1e-10 and kp4
    assert all(ka[k]["pass"] for k in ("KP1", "KP2", "KP3", "KP4", "KP5"))


def test_a3_prior_sd(prior_sds):
    sp = _json(SP, "sp_prior.json")["prior_sd"]
    assert list(sp) == list(prior.FUNCTIONAL_NAMES)
    worst = {}
    for kind in ("old", "wide"):
        worst["sp_prior.json " + kind] = _rel(prior_sds[kind], [sp[n][kind] for n in prior.FUNCTIONAL_NAMES])
    for label, r, _, kind, nf in _runs():
        worst[label] = _rel(prior_sds[kind][:nf], r["prior_sd"])
    _say("A3", "prior sd of the functionals, {} comparisons: largest relative difference {:.3e} ({}); scale 0 old {:.6e} wide {:.6e}".format(
        len(worst), max(worst.values()), max(worst, key=worst.get), prior_sds["old"][0], prior_sds["wide"][0]))
    assert max(worst.values()) < REL


# ------------------------------------------------------------------------------------------------ A4
def test_a4_map_and_lookup():
    maps = direction.load_map(_file(NT, "lever_arm_map.json"))
    meas = direction.load_measured_maps(_file(FD, "fd_measure_maps.npz"))
    kn1 = max(float(np.max(np.abs(maps[k] - meas[k]))) for k in direction.MAP_KEYS)
    stored = _json(NT, "nt_ka.json")["KN1"]
    nodes, worst = 0, 0.0
    edges = maps["eta_edges"]
    for k in range(edges.size - 1):
        aeta = 0.5 * (edges[k] + edges[k + 1])
        for key in ("r_p_cm", "sigma_rel_pt", "sigma_dphi_independent"):
            ok = np.isfinite(maps[key][k])
            pt = maps["mean_pt"][k][ok]
            got = direction.lookup(maps, key, pt, np.full(pt.size, aeta))
            worst = max(worst, float(np.max(np.abs(got - maps[key][k][ok]))))
            nodes += pt.size
    _say("A4", "map: {} arrays, largest |json - npz| {:.1e} (stored KN1 {}); lookup at {} nodes: largest |diff| {:.1e}".format(
        len(direction.MAP_KEYS), kn1, stored["largest_difference"], nodes, worst))
    assert kn1 == 0.0 and stored["pass"] and worst == 0.0
    with pytest.raises(ValueError):
        direction.load_map(_file(NT, "lever_arm_map.json"), sha256="0" * 64)


def test_a4_split_check():
    fd = _json(FD, "fd_measure.json")
    rows = direction.split_check(fd["table"], fd["KB_GeV_per_cm"])
    st = _json(NT, "nt_split_check.json")
    assert st["KB_GeV_per_cm"] == fd["KB_GeV_per_cm"] == direction.KB
    keys = ("f_direct", "f_model", "total_from_quadrature_over_total", "f_model_minus_f_direct", "mean_pT_GeV")
    worst = max(_rel([r[k] for r in rows], [c[k] for c in st["cells"]]) for k in keys)
    ind = np.array([c["sigma68_dphi_independent_rad"] for c in fd["table"]])
    cor = np.array([fd["KB_GeV_per_cm"] * c["r_p_cm"] * c["sigma68_relative_pT"] / c["mean_pT_GeV"] for c in fd["table"]])
    f = direction.shrink_factor(ind, cor)
    worst_f = _rel(f, [c["f_model"] for c in st["cells"]])
    _say("A4", "split check, {} cells: largest relative difference {:.3e}; shrink_factor against f_model {:.3e}".format(len(rows), worst, worst_f))
    assert len(rows) == 40 and worst < 1e-12 and worst_f < 1e-12


def test_a4_pool_statistics_z():
    path = _file(PHI_CACHE, "z_chain_s1.npz")
    stored = _json(NT, "nt_ka.json")["pool"]["Z"]
    maps = direction.load_map(_file(NT, "lever_arm_map.json"))
    z = np.load(path)
    f = lambda k: np.asarray(z[k], dtype=np.float64)
    w = f("w")
    lev = {s: direction.lever_arm(maps, f("gpt_" + s), np.abs(f("eg_" + s))) for s in "pn"}
    _, fpair = direction.pair_split(maps, f("gpt_p"), np.abs(f("eg_p")), f("gpt_n"), np.abs(f("eg_n")))
    _, _, d_rec = direction.opening_angles(f("pg_p"), f("pg_n"), f("cdphi"))
    got = direction.pair_statistics(w, lev["p"], lev["n"], fpair, d_rec)
    dn = stored["direction_noise"]
    pairs = [("lever_arm_cm_weighted_mean", stored), ("lever_arm_cm_quantiles_5_50_95", stored),
             ("split_factor_weighted_mean", dn), ("split_factor_quantiles_5_50_95", dn)]
    worst = {k: _rel(got[k], src[k]) for k, src in pairs}
    _say("A4", "Z pool, {} pairs: {} ; pairs used {} (stored {})".format(
        w.size, ", ".join("{} {:.3e}".format(k, v) for k, v in worst.items()), got["pairs_used"], dn["pairs_used"]))
    assert w.size == stored["pairs"] and got["pairs_used"] == dn["pairs_used"]
    assert max(worst.values()) < REL


# ------------------------------------------------------------------------------------------------ A5
def test_a5_interpolation_jpsi_rule_ss_all():
    res = _json(NI, "ni_fit_results.json")["configurations"]["Jpsi|rule, SS all"]
    D = np.load(_file(NI, "ni_data.npz"))
    z = np.load(_file(NI_CACHE, "ni_Jpsi.npz"))
    models = {"Jpsi": {"cells": [int(c) for c in z["cells"]], "h": {"N": z["N"]}}}
    B = interp.build_templates("Jpsi", ["N"], models, D["Jpsi_os"], D["Jpsi_ss_all"])
    cells = {}
    for c, d in B["cells"].items():
        cells[str(c)] = interp.fit_cell(d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"])["N"][0]
    st = res["variants"]["N"]
    worst, where = 0.0, ""
    for c, r in st["cells"].items():
        for k, v in r.items():
            if isinstance(v, bool):
                assert cells[c][k] == v, (c, k)
                continue
            dv = _rel(cells[c][k], v)
            if dv > worst:
                worst, where = dv, "cell {} {}".format(c, k)
    excl = interp.excluded_cells({"N": cells})
    assert excl == res["excluded_cells"] == []
    comb = interp.combine_cells(cells, res["excluded_cells"])
    worst_c = 0.0
    for k in ("sum_fixed_chi2", "sum_fixed_ndf", "sum_fixed_chi2_cells_used"):
        worst_c = max(worst_c, _rel(comb[k], st[k]))
    for k in ("combined_delta1e4", "combined_s"):
        for q in ("mean", "err", "chi2", "ndf"):
            worst_c = max(worst_c, _rel(comb[k][q], st[k][q]))
    cd, cs = comb["combined_delta1e4"], comb["combined_s"]
    _say("A5", "8 cells: largest relative difference {:.3e} ({}); combination {:.3e}; delta {:.4f} +- {:.4f} (1e-4), s {:.5f} +- {:.6f}, "
         "fixed chi2 {:.2f} / {}; cell 2: delta {:.4f}, s {:.6f}".format(worst, where, worst_c, cd["mean"], cd["err"], cs["mean"], cs["err"],
                                                                        comb["sum_fixed_chi2"], comb["sum_fixed_ndf"], cells["2"]["delta1e4"], cells["2"]["s"]))
    assert sorted(cells, key=int) == sorted(st["cells"], key=int)
    assert worst < REL and worst_c < REL


# ------------------------------------------------------------------------------------------------ A6
def test_a6_strength_pick():
    d = _json(NJ, "nj_data_run.json")
    scan = d["scan"]
    assert [prior.ell_key(e) for e in prior.ell_ladder(7)] == list(scan)
    best = prior.pick({k: scan[k]["honest_sum"] for k in scan})
    best_z = prior.pick({k: float(np.sum(scan[k]["honest_Z"])) for k in scan})
    best_j = prior.pick({k: float(np.sum(scan[k]["honest_J"])) for k in scan})
    _say("A6", "picked {} (Z rows {}, J/psi rows {}); stored {} ({}, {})".format(best, best_z, best_j, d["best_ell"], d["best_ell_by_Z_rows"], d["best_ell_by_J_rows"]))
    assert (best, best_z, best_j) == (d["best_ell"], d["best_ell_by_Z_rows"], d["best_ell_by_J_rows"])


# ------------------------------------------------------------------------------------------------ synthetic
def _demean_np(v, w, g, G):
    """map_analyse.demean (numpy), the reference for white."""
    sw = np.bincount(g, weights=w, minlength=G)
    return np.stack([v[:, j] - (np.bincount(g, weights=w * v[:, j], minlength=G) / sw)[g] for j in range(v.shape[1])], axis=1)


def test_white_soft_chunks():
    rng = np.random.default_rng(1)
    n, G = 500, 37
    g = rng.integers(0, G, n)
    w = rng.uniform(0.1, 2.0, n)
    V = rng.normal(size=(n, 4))
    out = helpers.white(torch.as_tensor(V, device=DEVICE), torch.as_tensor(w, device=DEVICE), torch.as_tensor(g, device=DEVICE), G).numpy()
    ref = _demean_np(V, w, g, G) * np.sqrt(w)[:, None]
    vec = helpers.white(torch.as_tensor(V[:, 0], device=DEVICE), torch.as_tensor(w, device=DEVICE), torch.as_tensor(g, device=DEVICE), G).numpy()
    means = np.stack([np.bincount(g, weights=np.sqrt(w) * out[:, j], minlength=G) for j in range(4)], axis=1)
    _say("helpers", "white against numpy: {:.1e}; group means after white {:.1e}".format(float(np.max(np.abs(out - ref))), float(np.max(np.abs(means)))))
    assert np.max(np.abs(out - ref)) < 1e-12 and np.array_equal(vec, out[:, 0]) and np.max(np.abs(means)) < 1e-12
    m = torch.tensor([81.0, 91.0, 101.0], dtype=torch.float64, device=DEVICE)
    s = helpers.soft(m, 81.0, 101.0, 0.25).numpy()
    assert abs(s[0] - 0.5) < 1e-12 and abs(s[2] - 0.5) < 1e-12 and abs(s[1] - 1.0) < 1e-12
    gi = torch.tensor([0, 1, 1], device=DEVICE)
    lo, hi, tau = (torch.tensor(v, dtype=torch.float64, device=DEVICE) for v in ([80.0, 90.0], [100.0, 92.0], [0.25, 0.5]))
    sg = helpers.soft_g(m, gi, lo, hi, tau).numpy()
    sig = lambda t: 1.0 / (1.0 + math.exp(-t))
    want = [sig((81.0 - 80.0) / 0.25) * sig((100.0 - 81.0) / 0.25), sig((91.0 - 90.0) / 0.5) * sig((92.0 - 91.0) / 0.5),
            sig((101.0 - 90.0) / 0.5) * sig((92.0 - 101.0) / 0.5)]
    assert np.max(np.abs(sg - np.array(want))) < 1e-12
    assert helpers.chunks(10, 3) == [slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 10)]
    assert helpers.t64([1, 2], device=DEVICE).dtype == torch.float64


def test_grid():
    s = grid.scale_vector(2)
    assert s.size == grid.NU and grid.scale_vector(1).size == grid.NU_STEP1
    assert np.sum(s[grid.NG:2 * grid.NG] == 2e-3) == 24 * 96 and np.sum(s[grid.NG:2 * grid.NG] == 8e-3) == 24 * 96
    assert np.all(s[grid.OFF["K"]:grid.OFF["L"]] == 0.15) and np.all(s[grid.OFF["L"]:] == 3e-3)
    assert np.max(np.abs(grid.ETA_C - grid.ETA_ROW)) < 1e-12 and list(np.bincount(grid.G_ROW)) == [12, 12, 12, 12]
    rng = np.random.default_rng(2)
    eta, phi = rng.uniform(-2.5, 2.5, 10000), rng.uniform(-np.pi, np.pi, 10000)
    c = grid.fine_cell(eta, phi)
    ct = grid.fine_cell(torch.as_tensor(eta, device=DEVICE), torch.as_tensor(phi, device=DEVICE)).numpy()
    assert np.array_equal(c, ct)
    assert np.array_equal((c // 96) // 6, grid.eta_bin(eta)) and np.array_equal((c % 96) // 8, grid.phi_bin(phi))
    e2, f2 = rng.uniform(-2.4, 2.4, 10000), rng.uniform(-np.pi, np.pi, 10000)
    rows = grid.row_of(eta, phi, e2, f2)
    iep, jp, ien, jn = grid.row_parts(rows)
    assert np.array_equal(iep, grid.eta_bin(eta)) and np.array_equal(jn, grid.phi_bin(f2))
    b = np.ravel_multi_index(([1, 1, 1, 2], [0, 5, 3, 0], [2, 2, 2, 2], [3, 8, 3, 3]), (8, 12, 8, 12))
    g, G = grid.groups_of(b)
    assert G == 3 and g[0] == g[1] and g[0] != g[2] and g[3] not in (g[0], g[2])
    m, wt = rng.normal(3.1, 0.03, 50), rng.uniform(0.5, 1.5, 50)
    sums = np.array([wt.sum(), (wt * m).sum(), (wt * m * m).sum(), (wt * wt).sum(), (wt * wt * m).sum(), (wt * wt * m * m).sum()])
    s0, mean, var = grid.data_rows(sums)
    want = float((wt * wt * (m - mean) ** 2).sum() / wt.sum() ** 2)
    assert abs(mean - (wt * m).sum() / wt.sum()) < 1e-12 and abs(var - want) / want < 1e-6
    a = rng.normal(size=(48, 96))
    assert grid.binned_of(a).shape == (8, 12) and abs(grid.corr(a, a)[0] - 1.0) < 1e-12 and grid.corr(a, a)[1] == 0.0
    x = rng.normal(size=grid.NU)
    parts = grid.split_fields(x)
    assert parts["O"][1, 0] == x[grid.NG + 96] and parts["L"][0] == x[grid.OFF["L"]]


def test_pool_mass():
    p, n = 10.0, 3
    pool = {"n": n, "gpt": np.full(2 * n, p), "eta": np.zeros(2 * n), "phi": np.array([0.0, 0.0, 0.0, np.pi, np.pi, np.pi])}
    want = 2.0 * np.sqrt(p * p + grid.M_MU ** 2)
    for form in ("dot", "sum"):
        assert np.max(np.abs(interp.pool_mass(pool, form=form) - want)) / want < 1e-12
    rng = np.random.default_rng(3)
    k = 20000
    pool = {"n": k, "gpt": rng.uniform(4.0, 60.0, 2 * k).astype(np.float32), "eta": rng.uniform(-2.4, 2.4, 2 * k).astype(np.float32),
            "phi": rng.uniform(-np.pi, np.pi, 2 * k).astype(np.float32)}
    a, b = interp.pool_mass(pool, form="dot"), interp.pool_mass(pool, form="sum")
    part = interp.pool_mass(pool, lo=100, n=50)
    _say("interp", "pool_mass: largest relative difference of the two forms {:.1e}".format(float(np.max(np.abs(a - b) / b))))
    assert np.max(np.abs(a - b) / b) < 1e-9 and np.array_equal(part, a[100:150])


class _Linear:
    """A linear block: row means Jr x + cr in offset groups, group means Jm x + cm, group variances Jv x + cv."""

    def __init__(self, rng, nu, nr=300, nm=40, G=25):
        t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=DEVICE)
        self.Jr, self.Jm, self.Jv = t(rng.normal(size=(nr, nu))), t(rng.normal(size=(nm, nu))), t(rng.normal(size=(nm, nu)))
        self.cr, self.cm, self.cv = t(rng.normal(size=nr)), t(rng.normal(size=nm)), t(rng.normal(size=nm))
        self.grp, self.G = torch.as_tensor(rng.integers(0, G, nr), device=DEVICE), G

    def stats(self, x):
        return {"mean": self.Jr @ x + self.cr, "mu": self.Jm @ x + self.cm, "v": self.Jv @ x + self.cv}

    def stats_and_jac(self, x):
        return self.stats(x), self.Jr, self.Jm, self.Jv

    def white(self, V, w):
        return helpers.white(V, w, self.grp, self.G)

    def chi2(self, st, d):
        return [float(torch.sum(self.white(d["y_r"] - st["mean"], d["w_r"]) ** 2)), float(torch.sum(d["w_mu"] * (d["y_mu"] - st["mu"]) ** 2)),
                float(torch.sum(d["w_v"] * (d["y_v"] - st["v"]) ** 2))]


def _linear_problem(rng, nu, nr=300):
    B = _Linear(rng, nu, nr=nr)
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=DEVICE)
    d = {"y_r": t(rng.normal(size=nr)), "w_r": t(rng.uniform(0.5, 2.0, nr)), "y_mu": t(rng.normal(size=40)), "w_mu": t(rng.uniform(0.5, 2.0, 40)),
         "y_v": t(rng.normal(size=40)), "w_v": t(rng.uniform(0.5, 2.0, 40))}
    Jw = B.white(B.Jr, d["w_r"]).numpy()
    rw = B.white(d["y_r"] - B.cr, d["w_r"]).numpy()
    sm, sv = np.sqrt(d["w_mu"].numpy()), np.sqrt(d["w_v"].numpy())
    Am, Av = B.Jm.numpy() * sm[:, None], B.Jv.numpy() * sv[:, None]
    ym, yv = (d["y_mu"] - B.cm).numpy() * sm, (d["y_v"] - B.cv).numpy() * sv
    return B, d, np.vstack([Jw, Am, Av]), np.concatenate([rw, ym, yv])


def test_gauss_newton_linear():
    rng = np.random.default_rng(4)
    nu = 60
    B, d, Aw, yw = _linear_problem(rng, nu)
    Q = rng.normal(size=(nu, nu))
    P = Q @ Q.T / nu + np.eye(nu)
    x_cf = solver.closed_form(Aw, yw, P)
    out = solver.gauss_newton([B], [d], torch.as_tensor(P, device=DEVICE), np.ones(nu), iters=10, tol=1e-9)
    dx = float(np.max(np.abs(out["x"].numpy() - x_cf)) / np.max(np.abs(x_cf)))
    _say("solver", "linear rows, {} unknowns: {} iterations, largest |GN - closed form| / max|x| {:.1e}".format(nu, out["iterations"], dx))
    assert dx < 1e-10 and out["iterations"] == 2 and out["stopped_before_the_cap"]
    assert abs(out["prior_term"] - float(x_cf @ P @ x_cf)) / out["prior_term"] < 1e-10


def test_solve_step2_wiring():
    """solve_step2 with the full prior of step two (scale "wide", ell 0.25) on a linear block over all 9,312 unknowns."""
    rng = np.random.default_rng(5)
    B, d, Aw, yw = _linear_problem(rng, grid.NU, nr=200)
    out = solver.solve_step2([B], [d], ell=0.25, scale="wide", iters=6, tol=1e-6, device=DEVICE)
    x_cf = solver.closed_form(Aw, yw, out["P"].numpy())
    dx = float(np.max(np.abs(out["x"].numpy() - x_cf)) / np.max(np.abs(x_cf)))
    _say("solver", "step two, linear block on {} unknowns: {} iterations, largest |GN - closed form| / max|x| {:.1e}".format(grid.NU, out["iterations"], dx))
    assert out["P"].device.type == "cpu" and dx < 1e-9 and out["iterations"] <= 3


def test_tiers_and_ladder():
    assert list(prior.tiers([0.1, 0.316, 0.5, 0.949, 1.2])) == [0, 0, 1, 2, 2]
    assert prior.ell_key(prior.ell_ladder(4)[3]) == "0.176777" and prior.ELL_Z_STEP1 == 0.176777
