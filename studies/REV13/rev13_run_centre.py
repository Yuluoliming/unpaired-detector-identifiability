# -*- coding: utf-8 -*-
"""REV13: the expected centre m of one injection (6.4 / C7).

usage:  python -B rev13_run_centre.py <run>       e.g. K_a_g0_1
writes: part_centre_<run>.npz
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

# run name -> the pseudo-experiment whose task.npz carries theta*, J, C, prior
RUN_TO_PE = {"K_a_g0_1": "K_a_g0_1_3", "S_d_g0_3": "S_d_g0_3_11"}


def main(run):
    t_start = time.time()
    pe = os.path.join(L.INPUTS, "pe_" + RUN_TO_PE[run])
    print("REV13 expected centre m of injection %s" % run)
    print("task.npz from %s" % pe)

    tk = np.load(os.path.join(pe, "task.npz"), allow_pickle=False)
    J = np.asarray(tk["J"], dtype=np.float64)
    C = np.asarray(tk["C"], dtype=np.float64)
    prior = np.asarray(tk["prior_sigma"], dtype=np.float64)
    sq_vtot = np.asarray(tk["sqrt_diag_V_tot"], dtype=np.float64)
    theta_star = np.asarray(tk["theta_star"], dtype=np.float64)
    used_Z = np.asarray(tk["used_Z"], dtype=bool)
    used_J = np.asarray(tk["used_J"], dtype=bool)
    names = [str(x) for x in tk["parameter_names"]]
    tk.close()
    print("statistics %d (used bins Z %d, J %d), theta* = %s"
          % (J.shape[0], int(used_Z.sum()), int(used_J.sum()),
             dict(zip(names, np.round(theta_star, 8)))))

    # C7: S_obs = S2(theta*) and S(theta) = S2(theta), both from the ref2 files.
    # The two resonances are needed at the same theta in every iteration, so both
    # samples stay resident (about 2.3 GB); they are the only large arrays held.
    print("ref2_Z ...")
    t0 = time.time()
    rz = L.load_sample(os.path.join(L.INPUTS, "ref2_Z.npz"))
    print("  loaded %.1f s, %d pair-draws, weight sum %.1f" % (time.time() - t0, rz["n"], rz["weight"].sum()))
    print("ref2_J ...")
    t0 = time.time()
    rj = L.load_sample(os.path.join(L.INPUTS, "ref2_J.npz"))
    print("  loaded %.1f s, %d pair-draws, weight sum %.3f (weighted sample)"
          % (time.time() - t0, rj["n"], rj["weight"].sum()))

    evals = {"n": 0}

    def s2(theta):
        t0 = time.time()
        vz, _ = L.resonance_statistics(rz, theta, L.Z_CELLS, L.Z_CLASSES,
                                       L.MASS_WINDOW["Z"], used_Z, return_info=True)
        vj, _ = L.resonance_statistics(rj, theta, L.J_CELLS, L.J_CLASSES,
                                       L.MASS_WINDOW["J"], used_J, return_info=True)
        vec = np.concatenate([vz, vj])
        evals["n"] += 1
        print("  S2(theta) #%d  %.2f s  non-finite %d"
              % (evals["n"], time.time() - t0, int(np.count_nonzero(~np.isfinite(vec)))))
        return vec

    good = np.ones(J.shape[0], dtype=bool)
    t0 = time.time()
    S_obs = s2(theta_star)
    print("S2(theta*) %.1f s" % (time.time() - t0))
    n_bad = int(np.count_nonzero(~np.isfinite(S_obs)))
    if n_bad:
        print("  %d non-finite statistics in S2(theta*); 6.1 item 5 not applicable to the "
              "centre, reported and kept" % n_bad)

    gn = L.GaussNewton(J, C, prior)
    t0 = time.time()
    centre = L.run_fit(gn, S_obs, s2, sq_vtot, 15, 1e-3)
    print("centre fit %.1f s: n_fits %d, converged %s" % (time.time() - t0,
                                                          centre["n_fits"], centre["converged"]))
    print("m = %s" % dict(zip(names, ["%.8g" % v for v in centre["theta"]])))
    moves = np.abs(centre["deltas"]) / sq_vtot
    for k in range(moves.shape[0]):
        print("   fit %2d: max|move|/sqrt(V_tot) = %.3e   at %s"
              % (k + 1, moves[k].max(),
                 names[int(np.argmax(moves[k]))]))
    print("m - theta* = %s" % dict(zip(names, ["%+.4g" % v for v in (centre["theta"] - theta_star)])))
    if not centre["converged"]:
        print("NOTE: 6.4 asks for every move below 1e-3 sqrt(V_tot) within 15 fits; "
              "this iteration did not get there.  Values at fit 15 are stored and reported.")

    np.savez(
        os.path.join(OUT, "part_centre_%s.npz" % run),
        m=np.asarray(centre["theta"], dtype=np.float64),
        m_n_fits=np.int64(centre["n_fits"]),
        # diagnostics
        converged=np.bool_(centre["converged"]),
        deltas=np.asarray(centre["deltas"], dtype=np.float64),
        moves_over_sqrtVtot=np.asarray(moves, dtype=np.float64),
        S2_at_theta_star=np.asarray(S_obs, dtype=np.float64),
        theta_star=theta_star,
        sqrt_diag_V_tot=sq_vtot,
        parameter_names=np.array(names),
        run=np.array(run),
    )
    print("saved part_centre_%s.npz; total %.1f s" % (run, time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
