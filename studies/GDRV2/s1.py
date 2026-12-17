# -*- coding: utf-8 -*-
"""S1: the second implementation's own known answers, before it touches the kit (README section 4, S1)."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sps

import driver as D
import g3fit3 as G3
import g3fit as G

out = {}
rng = np.random.default_rng(20261129)

# ---------------------------------------------------------------- 1. linear toy: statistics exactly J theta
n, k = 120, 12
J = rng.standard_normal((n, k))
B = rng.standard_normal((n // 3, 3, 3))
C = sla.block_diag(*[b @ b.T / 3.0 + 0.5 * np.eye(3) for b in B])
Ci = np.linalg.inv(C)
th = 0.3 * rng.standard_normal(k)
S0 = rng.standard_normal(n)
post = np.linalg.inv(J.T @ Ci @ J)
# (a) no noise: the injected vector comes back
a = G3.fit3(S0 + J @ th, lambda t: S0 + J @ t, J, C, np.full(k, np.inf), np.ones(k))
d_rec = float(np.max(np.abs(a["theta_hat"] - th) / np.abs(th)))
# (b) many draws with noise from C: chi-square near its number of degrees of freedom, pull standard normal
n_draw = 1000
L = np.linalg.cholesky(C)
fits = [G3.fit3(S0 + J @ th + L @ rng.standard_normal(n), lambda t: S0 + J @ t, J, C, np.full(k, np.inf), np.ones(k))
        for _ in range(n_draw)]
err_post = np.sqrt(np.diag(post))
pulls = np.array([(q["theta_hat"] - th) / err_post for q in fits])
chi2 = np.array([q["chi2"] for q in fits])
n_dof = n - k
out["1_linear_toy"] = {
    "noise_free_recovery_max_rel": d_rec, "noise_free_pass": bool(d_rec <= 1e-8),
    "chi2_mean": float(chi2.mean()), "chi2_mean_over_dof": float(chi2.mean() / n_dof),
    "chi2_per_draw_z_max": float(np.max(np.abs(chi2 - n_dof) / np.sqrt(2.0 * n_dof))),
    "pull_mean_abs_max": float(np.max(np.abs(pulls.mean(axis=0)))),
    "pull_mean_line_4.24_over_sqrt_n": 4.24 / np.sqrt(n_draw),
    "pull_sd_max_dev": float(np.max(np.abs(pulls.std(axis=0, ddof=1) - 1.0))),
    "pull_sd_line": 4.24 / np.sqrt(2.0 * n_draw),
    "pass": bool(d_rec <= 1e-8 and abs(chi2.mean() / n_dof - 1.0) < 4.24 * np.sqrt(2.0 / n_dof / n_draw)
                 and np.max(np.abs(pulls.mean(axis=0))) < 4.24 / np.sqrt(n_draw)
                 and np.max(np.abs(pulls.std(axis=0, ddof=1) - 1.0)) < 4.24 / np.sqrt(2.0 * n_draw))}
print("1 linear toy", out["1_linear_toy"])

# ---------------------------------------------------------------- 2. centre iteration with a closed-form bias
sig = np.exp(rng.uniform(-1.0, 1.0, k))
Pinv = np.diag(1.0 / sig ** 2)
F = J.T @ Ci @ J
bias = 0.05 * rng.standard_normal(n)          # a known constant bias of the model statistics
th2 = 0.4 * sig * rng.standard_normal(k)
true_stat = lambda t: S0 + J @ t
model_stat = lambda t: S0 + J @ t + bias
S_obs = true_stat(th2)
m_closed = np.linalg.solve(F + Pinv, F @ th2 - J.T @ Ci @ bias)
err2 = np.sqrt(np.diag(np.linalg.inv(F + Pinv)))
it = D.centre_iteration(S_obs, model_stat, J, C, sig, err2)
d_m = float(np.max(np.abs(it["theta"] - m_closed) / err2))
out["2_centre_iteration"] = {"closed_form_distance_in_errors": d_m, "n_fits": it["n_fits"],
                             "converged": bool(it["converged"]), "max_fits_allowed": 15,
                             "pass": bool(d_m <= 1e-3 and it["n_fits"] <= 15 and it["converged"])}
print("2 centre", out["2_centre_iteration"])

# the same function stops at the count the text allows: a model whose iteration cannot reach 1e-3
hard = lambda t: S0 + J @ t + 1e-2 * np.ones(n) * (1.0 if t[0] > 0 else 0.0)   # a jump at t[0] = 0
it_hard = D.centre_iteration(S_obs, model_stat, J, C, sig, err2, max_fits=15, tol=0.0)
out["2_centre_stops_at_15"] = {"n_fits": it_hard["n_fits"], "converged": bool(it_hard["converged"]),
                               "pass": bool(it_hard["n_fits"] == 15 and not it_hard["converged"])}
print("2b stops at", out["2_centre_stops_at_15"])

# ---------------------------------------------------------------- 3. the D1 arithmetic
err3 = np.array([1e-4, 2e-2, 1.7e-4, 1.7e-4, 6e-4, 9e-4, 1.7e-4, 8e-3, 3e-4, 3e-4, 6e-4, 1e-3])
A3 = np.zeros(12)
B3 = A3 + 0.0012 * err3                     # a two-point cycle of half distance 0.0006 in units of the error
ok, mid, half, info = D.d1_decision([A3, B3, A3, B3], err3)
takes = bool(ok and np.allclose(mid, 0.5 * (A3 + B3)) and abs(half - 0.0006) < 1e-9)
# (a) condition 1 fails: the 15th against the 13th differs by more than 1e-3
ok_a, _, _, info_a = D.d1_decision([A3, B3, A3, B3 + 0.004 * err3], err3)
# (b) condition 2 fails: half distance above 0.00707 with the cycle condition met
B3f = A3 + 0.02 * err3
ok_b, _, _, info_b = D.d1_decision([A3, B3f, A3, B3f], err3)
out["3_d1"] = {"takes_midpoint": takes, "half_distance": half, "info_accept": info,
               "refuses_when_cycle_condition_fails": bool(not ok_a), "info_refuse_a": info_a,
               "refuses_when_distance_condition_fails": bool(not ok_b), "info_refuse_b": info_b,
               "pass": bool(takes and not ok_a and not ok_b)}

# the whole path end to end: a statistics function whose iteration really cycles between two points
class Cycle:
    """A statistics function whose iteration cycles between two points: a jump at t[0] = 0."""
    def __init__(self, amp):
        self.amp = amp

    def __call__(self, t):
        return S_obs + self.amp * np.ones(n) * (1.0 if t[0] > 0 else -1.0)


cyc = Cycle(5e-12)
it_c = D.centre_iteration(S_obs, cyc, J, C, sig, err2 * 1e-9, max_fits=15, tol=1e-3)
ok_c, mid_c, half_c, info_c = D.d1_decision(it_c["points"], it_c["err"])
it_far = D.centre_iteration(S_obs, Cycle(8e-12), J, C, sig, err2 * 1e-9, max_fits=15, tol=1e-3)
ok_far, _, half_far, info_far = D.d1_decision(it_far["points"], it_far["err"])
out["3_d1_end_to_end"] = {"n_fits": it_c["n_fits"], "converged": bool(it_c["converged"]), "d1_ok": bool(ok_c),
                          "half": half_c, "info": info_c,
                          "midpoint_is_half_way": bool(ok_c and np.allclose(mid_c, 0.5 * (it_c["points"][-2] + it_c["points"][-1]))),
                          "refusal_end_to_end": {"d1_ok": bool(ok_far), "half": half_far, "info": info_far}}

# ---------------------------------------------------------------- 4. the pool known answers of 6.1 item 2
D.setup()
pool = D.load_pool("z")
import g3fit as G
f = G.fsh()
n_z, n_f = int(pool["n"]), int(pool["inF"].sum())
# identical pair rows: rebuild the val part and compare with the pair file row by row
import glob
import os
from otus_fastsim import caliber
cols = ("event_index", "muon_index", "split", "nMuon", "gen_pt", "gen_eta", "gen_phi", "gen_charge",
        "reco_pt", "reco_eta", "reco_phi", "reco_charge")
acc = {kk: [] for kk in cols}
for p in sorted(glob.glob(os.path.join(f.P_SIM, "part-*.npz"))):
    with np.load(p) as z:
        sel = z["split"] != 0
        rows = {kk: z[kk][sel] for kk in cols + ("dR", "pass_dxy")}
    g = (caliber.mask_from_mapping(rows, "Bprime") & (rows["reco_pt"] > 3.5) & (np.abs(rows["reco_eta"]) < 2.4)
         & (rows["reco_charge"] != 0))
    for kk in cols:
        acc[kk].append(rows[kk][g])
good = {kk: np.concatenate(v) for kk, v in acc.items()}
m = good["split"] == 1
rows = {kk: v[m] for kk, v in good.items()}
ev = rows["event_index"].astype(np.int64)
order = np.lexsort((rows["muon_index"].astype(np.int64), ev))
ev_s = ev[order]
first = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1]])
count = np.diff(np.r_[first, ev_s.size])
aa, bb = order[first[count == 2]], order[first[count == 2] + 1]
opp = rows["reco_charge"][aa].astype(np.int64) * rows["reco_charge"][bb].astype(np.int64) < 0
aa, bb = aa[opp], bb[opp]
with np.load(f.P_CZ) as z:
    cz = {kk: z[kk] for kk in ("event_id", "gen_pt1", "gen_pt2", "gen_eta1", "gen_phi2", "gen_q1", "reco_pt2")}
identical = bool(aa.size == cz["event_id"].size and np.array_equal(rows["event_index"][aa], cz["event_id"])
                 and np.array_equal(rows["gen_pt"][aa], cz["gen_pt1"]) and np.array_equal(rows["gen_pt"][bb], cz["gen_pt2"])
                 and np.array_equal(rows["gen_eta"][aa], cz["gen_eta1"]) and np.array_equal(rows["gen_phi"][bb], cz["gen_phi2"])
                 and np.array_equal(rows["gen_charge"][aa].astype(np.int8), cz["gen_q1"])
                 and np.array_equal(rows["reco_pt"][bb], cz["reco_pt2"]))
out["4_pool_known_answers"] = {"Z_pairs": n_z, "Z_pairs_wanted": 812985, "F_pairs": n_f, "F_pairs_wanted": 385185,
                               "val_rows_identical_to_pair_file": identical,
                               "pass": bool(n_z == 812985 and n_f == 385185 and identical)}
print("4 pool", out["4_pool_known_answers"])

out["all_pass"] = bool(out["1_linear_toy"]["pass"] and out["2_centre_iteration"]["pass"]
                       and out["2_centre_stops_at_15"]["pass"] and out["3_d1"]["pass"]
                       and out["3_d1_end_to_end"]["d1_ok"] and out["3_d1_end_to_end"]["midpoint_is_half_way"]
                       and not out["3_d1_end_to_end"]["refusal_end_to_end"]["d1_ok"]
                       and out["4_pool_known_answers"]["pass"])
print("ALL PASS", out["all_pass"])
with open(D.OUT + r"\S1_known_answers.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("wrote S1_known_answers.json")

