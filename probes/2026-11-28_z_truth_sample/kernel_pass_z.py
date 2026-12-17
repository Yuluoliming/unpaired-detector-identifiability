# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the new Z truth sample through the frozen kernel, against the
full-simulation truth pool through the same kernel, in the statistics of the G3-r fit.

Both truth samples go through g3fit3_gpu.make_model at theta = 0 (the kernel alone, no correction).  The
statistics per bin (mean mass, variance, charge statistic) are formed as in the fit, on the bins G3-r used for
the Z.  Their difference, new minus old, is then pushed through the fit's own algebra of the data's sample size
(studies/G3-r/parts/config_D.npz): if the data stay as they are and the model's Z truth is replaced, the fitted
parameters move by  - A^-1 J^T C^-1 (new - old).  The J/psi rows are left untouched.

This is a linear estimate with the cells, statistics and J/psi model of G3-r.  The two truth samples also differ
in the Z pT and rapidity (PYTHIA 8 alone against MadGraph + PYTHIA 6), and neither is weighted to the data.

Written before looking (2026-11-28, 02:58):
 M1  the mean-mass statistic, averaged over the Z bins with their expected counts, new minus old: between -55
     and -30 MeV (at generator level the window mean differs by -44 MeV).
 M2  the scale a moves by between -7e-4 and -2e-4 in both groups.
 M3  the energy loss eps moves down in both groups, by between 1e-3 and 6e-3: with the J/psi rows fixed, a shift
     of the Z alone has to be shared between a and eps.
 M4  c, s and d each move by less than 3 of their G3-r total errors.  Probability 0.6.

ERRATUM (2026-11-28, 04:30): new_pool() below reads columns 6 and 10 of the ZTG1 files as the charge.  They hold
the sign of the PDG code, which is minus the charge.  The shifts of d (and of c, s) printed by this script are
wrong for that reason; a, kappa and eps hardly change.  The code is left as it was run; see d_shift_anatomy.py.

usage: python -B kernel_pass_z.py     (one GPU job; about a minute)
"""
import glob
import json
import os
import sys

import numpy as np

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402

PARS = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1")
PARTS = os.path.join(ROOT, "studies", "G3-r", "parts")


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def sums_of(pool, seed, n_rep):
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), seed, n_rep=n_rep)
    s = to_np(GG.model_sums(m, None))
    GG.free(m)
    return s


def new_pool(files):
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 16) for p in files])
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    return {"n": int(a.shape[0]), "q": cat(6, 10).astype(np.int8), "pt": cat(3, 7).astype(np.float32), "gpt": cat(3, 7).astype(np.float64),
            "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}


def main():
    GG.setup()
    cfg = np.load(os.path.join(PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    old = G3.load_pool_z(os.path.join(PARTS, "pool_Z.npz"))
    files = sorted(glob.glob("D:/otus_program_data/ZTG1/part_*.bin"))
    sets = {"old_seed_1": sums_of(old, [74130001], 16), "old_seed_2": sums_of(old, [74130002], 16),
            "new_files_1_to_12": sums_of(new_pool(files[:12]), [74130011], 2), "new_files_13_to_24": sums_of(new_pool(files[12:24]), [74130012], 2)}
    st = {k: G3.stats3("Z", v)[0] for k, v in sets.items()}
    n_exp = {k: v[:, 9] for k, v in sets.items()}
    proj = cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"])
    nz = 3 * int(used.sum())

    def shift(a, b):
        d = np.zeros(cfg["J"].shape[0])
        d[:nz] = (st[a] - st[b])[used].reshape(-1)
        return -proj @ d, d[:nz].reshape(-1, 3)

    th, dst = shift("new_files_1_to_12", "old_seed_1")
    th2, dst2 = shift("new_files_13_to_24", "old_seed_2")
    th_null_old, _ = shift("old_seed_2", "old_seed_1")
    th_null_new, _ = shift("new_files_13_to_24", "new_files_1_to_12")
    w = cfg["expect_Z"][used]
    avg = lambda d: [float(np.sum(w * d[:, i]) / w.sum()) for i in range(3)]
    err_tot, err_stat, prior = cfg["err"], np.sqrt(np.diag(cfg["V_stat"])), cfg["prior"]
    res = {"entries": {k: float(v.sum()) for k, v in n_exp.items()}, "used_Z_bins": int(used.sum()),
           "statistics_new_minus_old_averaged_over_bins": {"mean_mass_MeV": 1000 * avg(dst)[0], "variance_GeV2": avg(dst)[1], "charge_statistic": avg(dst)[2],
                                                           "second_pair_of_samples_mean_mass_MeV": 1000 * avg(dst2)[0]},
           "parameters": {}}
    print("entries:", {k: int(v) for k, v in res["entries"].items()})
    print("statistics, new minus old, averaged over the Z bins: mean %.1f MeV (second pair %.1f) ; variance %+.4f GeV^2 ; charge statistic %+.2e" % (
        1000 * avg(dst)[0], 1000 * avg(dst2)[0], avg(dst)[1], avg(dst)[2]))
    print("%-9s %10s %10s %9s %9s | %9s %9s | %9s %9s" % ("par", "shift", "2nd pair", "in stat", "in prior", "null old", "null new", "stat err", "G3r err"))
    for i, p in enumerate(PARS):
        res["parameters"][p] = {"shift": float(th[i]), "shift_second_pair": float(th2[i]), "in_statistical_errors": float(th[i] / err_stat[i]),
                                "in_prior_widths": float(th[i] / prior[i]), "in_G3r_total_errors": float(th[i] / err_tot[i]),
                                "null_old_two_seeds": float(th_null_old[i]), "null_new_two_halves": float(th_null_new[i])}
        print("%-9s %+10.2e %+10.2e %+9.1f %+9.2f | %+9.1e %+9.1e | %9.2e %9.2e" % (
            p, th[i], th2[i], th[i] / err_stat[i], th[i] / prior[i], th_null_old[i], th_null_new[i], err_stat[i], err_tot[i]))
    with open(os.path.join(HERE, "kernel_pass_z.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
