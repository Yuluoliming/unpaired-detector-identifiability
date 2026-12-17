# -*- coding: utf-8 -*-
"""REV13: one pseudo-experiment of G3-r, from the kernel draw to the pull.

usage:  python -B rev13_run_pe.py <tag>          e.g. K_zero_0
writes: part_<tag>.npz
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "8")

sys.stdout.reconfigure(encoding="utf-8")

import time

import numpy as np

import rev13_lib as L

OUT = os.path.dirname(os.path.abspath(__file__))


def main(tag):
    t_start = time.time()
    pe = os.path.join(L.INPUTS, "pe_" + tag)
    print("REV13 pseudo-experiment %s" % tag)
    print("folder %s" % pe)

    tk = np.load(os.path.join(pe, "task.npz"), allow_pickle=False)
    J = np.asarray(tk["J"], dtype=np.float64)
    C = np.asarray(tk["C"], dtype=np.float64)
    prior = np.asarray(tk["prior_sigma"], dtype=np.float64)
    sq_vtot = np.asarray(tk["sqrt_diag_V_tot"], dtype=np.float64)
    theta_star = np.asarray(tk["theta_star"], dtype=np.float64)
    used_Z = np.asarray(tk["used_Z"], dtype=bool)
    used_J = np.asarray(tk["used_J"], dtype=bool)
    m_given = np.asarray(tk["m"], dtype=np.float64)
    configuration = str(tk["configuration"])
    n_d_Z = int(tk["n_d_Z"])
    n_d_J = int(tk["n_d_J"])
    names = [str(x) for x in tk["parameter_names"]]
    tk.close()
    n_stat = J.shape[0]
    print("configuration %s, n_d_Z %d, n_d_J %d, statistics %d, used bins Z %d J %d"
          % (configuration, n_d_Z, n_d_J, n_stat, int(used_Z.sum()), int(used_J.sum())))
    print("theta*: %s" % dict(zip(names, np.round(theta_star, 8))))
    t_task = time.time() - t_start

    # ---- statistics of the pseudo-data (injection applied)
    print("data_Z ...")
    t0 = time.time()
    samp = L.load_sample(os.path.join(pe, "data_Z.npz"))
    Sz, infoz = L.resonance_statistics(samp, theta_star, L.Z_CELLS, L.Z_CLASSES,
                                       L.MASS_WINDOW["Z"], used_Z, return_info=True)
    print("  loaded+computed %.1f s; pairs used %d of %d, statistics %d, non-finite %d, "
          "same-charge pairs %d, min entries of a used bin %d"
          % (time.time() - t0, infoz["n_pairs_used"], infoz["n_pairs_total"], infoz["n_statistics"],
             infoz["n_nonfinite"], infoz["n_same_charge_pairs"], infoz["min_entries_used_bin"]))
    del samp

    print("data_J ...")
    t0 = time.time()
    samp = L.load_sample(os.path.join(pe, "data_J.npz"))
    Sj, infoj = L.resonance_statistics(samp, theta_star, L.J_CELLS, L.J_CLASSES,
                                       L.MASS_WINDOW["J"], used_J, return_info=True)
    print("  loaded+computed %.1f s; pairs used %d of %d, statistics %d, non-finite %d, "
          "same-charge pairs %d, min entries of a used bin %d"
          % (time.time() - t0, infoj["n_pairs_used"], infoj["n_pairs_total"], infoj["n_statistics"],
             infoj["n_nonfinite"], infoj["n_same_charge_pairs"], infoj["min_entries_used_bin"]))
    del samp
    S_obs = np.concatenate([Sz, Sj])
    S_obs = np.asarray(S_obs, dtype=np.float64)
    print("S_obs assembled: %d statistics, %d non-finite" % (S_obs.size, int(np.count_nonzero(~np.isfinite(S_obs)))))

    # 6.1 item 5: a non-finite statistic of the pseudo-data is dropped, the fit goes on
    good = np.isfinite(S_obs)
    n_dropped = int(np.count_nonzero(~good))
    if n_dropped:
        S_obs = S_obs[good]
        J = J[good]
        C = C[np.ix_(good, good)]
        print("  dropped %d non-finite statistics (6.1 item 5); statistics left %d"
              % (n_dropped, S_obs.size))

    # ---- the model of this pseudo-experiment, kept in memory for the iterations
    print("model_Z ...")
    t0 = time.time()
    mz = L.load_sample(os.path.join(pe, "model_Z.npz"))
    print("  loaded %.1f s, %d pair-draws" % (time.time() - t0, mz["n"]))
    print("model_J ...")
    t0 = time.time()
    mj = L.load_sample(os.path.join(pe, "model_J.npz"))
    print("  loaded %.1f s, %d pair-draws" % (time.time() - t0, mj["n"]))

    evals = {"n": 0}

    def sfun(theta):
        t0 = time.time()
        vz, iz = L.resonance_statistics(mz, theta, L.Z_CELLS, L.Z_CLASSES,
                                        L.MASS_WINDOW["Z"], used_Z, return_info=True)
        vj, ij = L.resonance_statistics(mj, theta, L.J_CELLS, L.J_CLASSES,
                                        L.MASS_WINDOW["J"], used_J, return_info=True)
        vec = np.concatenate([vz, vj])
        if n_dropped:
            vec = vec[good]
        evals["n"] += 1
        evals.setdefault("info", []).append((iz, ij))
        print("  S(theta) #%d  %.2f s  non-finite %d  empty used bins Z %d J %d"
              % (evals["n"], time.time() - t0, int(np.count_nonzero(~np.isfinite(vec))),
                 iz["n_empty_used_bins"], ij["n_empty_used_bins"]))
        return vec

    t0 = time.time()
    S0 = sfun(np.zeros(12))
    print("S_model_at_zero %.2f s" % (time.time() - t0))

    gn = L.GaussNewton(J, C, prior)
    t0 = time.time()
    fit = L.run_fit(gn, S_obs, sfun, sq_vtot, 5, 0.1)
    print("fit %.2f s: n_fits %d, converged %s" % (time.time() - t0, fit["n_fits"], fit["converged"]))
    print("theta_hat: %s" % dict(zip(names, np.round(fit["theta"], 8))))
    print("chi2 %.6f" % fit["chi2"])

    pull_given = (fit["theta"] - m_given) / sq_vtot
    print("m (from task.npz): %s" % dict(zip(names, ["%.4g" % v for v in m_given])))
    print("pull (using m from task.npz): %s" % dict(zip(names, ["%+.3f" % v for v in pull_given])))

    first = fit["deltas"][0]
    ratio = np.abs(first) / prior
    inside = bool(np.all(ratio < 2.0))
    print("first step / prior width: %s -> inside two prior widths: %s"
          % (dict(zip(names, ["%.3f" % v for v in ratio])), inside))
    print("last move / sqrt(V_tot): %s"
          % dict(zip(names, ["%.3g" % v for v in (np.abs(fit["deltas"][-1]) / sq_vtot)])))

    resid = fit["resid"]
    print("non-finite statistics in S_obs: %d" % int(np.count_nonzero(~np.isfinite(S_obs))))
    print("model S(theta) evaluations: %d" % evals["n"])

    np.savez(
        os.path.join(OUT, "part_%s.npz" % tag),
        S_obs=S_obs,
        S_model_at_zero=S0,
        theta_hat=np.asarray(fit["theta"], dtype=np.float64),
        n_fits=np.int64(fit["n_fits"]),
        chi2=np.float64(fit["chi2"]),
        pull=np.asarray(pull_given, dtype=np.float64),
        # diagnostics (not part of the 22 answers)
        S_hat=np.asarray(fit["S_hat"], dtype=np.float64),
        resid=np.asarray(resid, dtype=np.float64),
        deltas=np.asarray(fit["deltas"], dtype=np.float64),
        converged=np.bool_(fit["converged"]),
        first_step_over_prior=np.asarray(ratio, dtype=np.float64),
        first_step_inside_two_prior=inside,
        sqrt_diag_V_tot=sq_vtot,
        m_from_task=m_given,
        theta_star=theta_star,
        parameter_names=np.array(names),
        n_statistics=np.int64(n_stat),
        tag=np.array(tag),
        configuration=np.array(configuration),
    )
    print("saved part_%s.npz; total %.1f s (task %.1f s)" % (tag, time.time() - t_start, t_task))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
