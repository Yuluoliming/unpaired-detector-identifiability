"""Quick smoke test for otus_fastsim.metrics (temporary)."""

import json
import sys

import numpy as np

from otus_fastsim import metrics as M


def check(name, condition, detail=""):
    status = "OK" if condition else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not condition:
        raise AssertionError(name)


print("torch imported:", "torch" in sys.modules)
check("no torch", "torch" not in sys.modules)
check("D4 cells", M.GRID_D4.n_cells == 40, M.GRID_D4.n_cells)
check("D4 outside", M.GRID_D4.outside_index == 40)
check("FINE cells", M.GRID_FINE.n_cells == 288, M.GRID_FINE.n_cells)
check("FINE outside", M.GRID_FINE.outside_index == 288)
check("label", M.GRID_D4.cell_label(0) == "eta0_pt0_qp", M.GRID_D4.cell_label(0))
check("label last", M.GRID_D4.cell_label(39) == "eta3_pt4_qm", M.GRID_D4.cell_label(39))
check("labels len", len(M.GRID_D4.cell_labels()) == 40)

# cell_index
ci = M.cell_index(np.array([10.0, 10.0, 10.0, 250.0, 1.0, 10.0]),
                  np.array([0.3, 0.3, 0.3, 0.1, 0.1, 2.5]),
                  np.array([1, -1, 1, 1, 1, -1]), M.GRID_D4)
print("cell_index:", ci)
check("cell_index q", ci[0] == 4 and ci[1] == 5)
check("cell_index outside pt", ci[3] == 40)
check("cell_index outside pt low", ci[4] == 40)
check("cell_index outside eta", ci[5] == 40)
scalar = M.cell_index(10.0, 0.3, 1, M.GRID_D4)
check("scalar cell", int(scalar) == 4, scalar)

# residuals
res = M.residuals([10.0, 0.0], [0.5, 0.5], [3.0, -3.0], [10.0, 2.0], [0.55, 0.5], [-3.1, 3.1])
print("residuals:", {k: v.tolist() for k, v in res.items()})
check("r_k invalid sentinel", res["r_k"][1] == -1.0)
check("d_phi fold", abs(res["d_phi"][0] - (2 * np.pi - 6.1)) < 1e-12)

# sample_stats
s = M.sample_stats(np.array([1.0, 2.0, 3.0]))
print("sample_stats:", s)
check("stats N", s["N"] == 3 and s["med"] == 2.0)
e = M.sample_stats(np.array([]))
check("empty stats", e["N"] == 0 and e["med"] is None)
nan = M.sample_stats(np.array([np.nan, np.inf, -np.inf]))
check("all nan stats", nan["N"] == 0 and nan["sigma68"] is None)

# cell_stats
rng = np.random.default_rng(1)
n = 100
pt = rng.uniform(3.5, 39.5, n)
eta = rng.uniform(0.0, 2.3, n)
q = rng.choice([-1, 1], n)
cells = M.cell_index(pt, eta, q, M.GRID_D4)
cs = M.cell_stats(rng.normal(size=n), cells, M.GRID_D4)
print("cell_stats used:", cs["n_used"], "outside:", cs["outside"]["N"], "cells:", len(cs["cells"]))
check("cell_stats len", len(cs["cells"]) == 40)
check("cell_stats json", isinstance(json.dumps(cs), str))

# ks
k = M.ks_1d([1, 2, 3], [1, 2, 4])
print("ks:", k)
check("ks stat", k["statistic"] is not None)
check("ks empty", M.ks_1d([], [1.0])["statistic"] is None)

# mmd
a = rng.normal(size=(400, 3))
b = rng.normal(size=(300, 3))
mm = M.mmd2(a, b, seed=20261106, max_points=200)
print("mmd:", {kk: mm[kk] for kk in ("mmd2", "bandwidth", "n_a", "n_b", "dim", "bandwidth_n")})
check("mmd finite", np.isfinite(mm["mmd2"]))
mm3 = M.mmd2_3d(a, b, seed=20261106, max_points=200)
check("mmd3 dim", mm3["dim"] == 3)
mm_same = M.mmd2(a, a, seed=20261106, max_points=200)
check("mmd self small", abs(mm_same["mmd2"]) < 0.05, mm_same["mmd2"])
mm_empty = M.mmd2(np.empty((0, 3)), b, seed=20261106)
check("mmd empty", mm_empty["mmd2"] is None and mm_empty["n_a"] == 0)
mm_empty_3d = M.mmd2_3d([], [], seed=1)
check("mmd3 empty", mm_empty_3d["mmd2"] is None)

# compare_cells
n2 = 2000
pt2 = rng.uniform(3.5, 39.5, n2)
eta2 = rng.uniform(0.0, 2.3, n2)
q2 = rng.choice([-1, 1], n2)
cells2 = M.cell_index(pt2, eta2, q2, M.GRID_D4)
truth = {"r_k": rng.normal(0.0, 0.02, n2), "d_eta": rng.normal(0, 0.001, n2), "d_phi": rng.normal(0, 0.001, n2)}
model = {"r_k": truth["r_k"] + 0.002, "d_eta": truth["d_eta"], "d_phi": truth["d_phi"]}
cmp = M.compare_cells(model, truth, cells2, cells2, M.GRID_D4, seed=20261106, mmd_max_points=300)
print("compare summary:", json.dumps(cmp["summary"], default=float)[:400])
print("compare n cells:", len(cmp["cells"]))
check("compare json", isinstance(json.dumps(cmp), str))
check("offset positive", cmp["summary"]["offset"]["median"] > 0.0)

# bootstrap
boot = M.bootstrap_perfect_model(truth, cells2, M.GRID_D4, n_boot=3, seed=20261106, event_key=np.arange(n2) // 2, mmd_max_points=200)
print("boot unit:", boot["resampling_unit"], "offset std:", boot["per_metric"]["offset"]["std"])
check("boot unit", boot["resampling_unit"] == "event")
check("boot cells", len(boot["per_cell"]) == len(cmp["cells"]))

# zero_reference
half = np.arange(n2) % 2 == 0
za = {k: v[half] for k, v in truth.items()}
zb = {k: v[~half] for k, v in truth.items()}
zero = M.zero_reference(za, zb, cells2[half], cells2[~half], M.GRID_D4, n_boot=2, seed=20261106, event_key_b=np.arange(int((~half).sum())) // 3, mmd_max_points=200)
print("zero split:", zero["split_rule"][:80])
check("zero json", isinstance(json.dumps(zero), str))

# profiles
phi = rng.uniform(-np.pi, np.pi, n2)
prof = M.profiles(truth["r_k"], cells2, M.GRID_D4, phi=phi, eta_edges=(0.0, 0.6, 1.2, 1.8, 2.4), n_phi_bins=6)
print("profiles lens:", len(prof["pt"]), len(prof["eta"]), len(prof["phi"]))
check("profiles pt", len(prof["pt"]) == 2 * M.GRID_D4.n_pt)
check("profiles eta", len(prof["eta"]) == 2 * M.GRID_D4.n_eta)
check("profiles phi", len(prof["phi"]) == 4 * 2 * 6)
check("profiles json", isinstance(json.dumps(prof), str))

# pair_metrics
pi = np.arange(0, 100)
pj = np.arange(100, 200)
pr = M.pair_metrics(truth["r_k"][:200], pi, pj, seed=20261106, mmd_max_points=100, reference_r_k=truth["r_k"][:200])
print("pair:", pr["n_pairs"], pr["n_used"], pr["pearson"], pr["mmd2"]["dim"] if pr["mmd2"] else None)
check("pair dim", pr["mmd2"]["dim"] == 2)
pr0 = M.pair_metrics(np.array([1.0, 2.0]), [], [], seed=1)
check("pair empty", pr0["n_pairs"] == 0 and pr0["pearson"] is None)

print("ALL SMOKE CHECKS PASSED")
