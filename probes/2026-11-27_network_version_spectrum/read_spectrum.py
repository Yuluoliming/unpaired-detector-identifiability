# -*- coding: utf-8 -*-
"""Second look at the output of spectrum.py: is the difference seen in its known-answer check the noise of a
finite model, and how much of the count of "fixed by the data" combinations is noise.  A probe: nothing here is a
result.

usage: python -B read_spectrum.py <folder of the sandbox run-through used by spectrum.py> [sandbox level, default 2]

1. Known answer.  Moving the muons of one |eta| group together (the library) and moving them bin by bin (the sum
   of four basis functions) differ only by which pairs cross the edge of the mass window, so the difference must
   be of the size of the model noise of J, which is measured here from the two independent reference models:
   noise = rms(J_1 T - J_2 T) / sqrt 2.
2. Spectrum.  The cross product J_1^T C^-1 J_2 is F + N with N of mean zero; noise spreads the eigenvalues to
   both sides, so the eigenvalues below -9 count the spurious ones above +9.  The noise alone,
   T = (J_1 - J_2)^T C^-1 (J_1 - J_2) / 2, is given in the same units.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.abspath(sys.argv[1])
os.environ["G3F_SANDBOX"] = sys.argv[2] if len(sys.argv) > 2 else "2"
sys.path.insert(0, RUN)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = [sys.argv[0], RUN] + sys.argv[2:]

import spectrum as S  # noqa: E402
from scipy import linalg as sla  # noqa: E402

g3 = S.g3
PARS = S.PARS


def q(v, d=3):
    return float("{:.{}g}".format(float(v), d))


def main():
    ctx = g3.context()
    f = ctx["f"]
    cfg = g3.load_cfg("D")
    prior12 = np.asarray(cfg["prior"], dtype=np.float64)
    basis, _ = S.build_basis(f, prior12)
    z = np.load(os.path.join(HERE, "jacobians.npz"), allow_pickle=False)
    J1, J2, prior = z["J1"], z["J2"], z["prior"]
    assert J1.shape[1] == len(basis) and np.allclose(prior, [b["prior"] for b in basis])
    Cm = np.asarray(cfg["C"], dtype=np.float64)
    cho = sla.cho_factor(Cm)
    lib = np.asarray(cfg["J"], dtype=np.float64)
    Tm = S.combos(basis)
    scale = np.sqrt(np.diag(Cm))[:, None] / prior12[None, :]
    m1, m2 = J1 @ Tm, J2 @ Tm
    out = {"known_answer": {}}
    F_lib = np.diag(lib.T @ sla.cho_solve(cho, lib)) * prior12 ** 2
    F_m1 = np.diag(m1.T @ sla.cho_solve(cho, m1)) * prior12 ** 2
    d1, dn = m1 - lib, (m1 - m2) / np.sqrt(2.0)
    T_diff = np.diag(d1.T @ sla.cho_solve(cho, d1)) * prior12 ** 2
    T_noise = np.diag(dn.T @ sla.cho_solve(cho, dn)) * prior12 ** 2
    for k, p in enumerate(PARS):
        out["known_answer"][p] = {
            "rms_J": q(np.sqrt(np.mean((lib[:, k] / scale[:, k]) ** 2))),
            "rms_difference_sum_of_bins_minus_library": q(np.sqrt(np.mean((d1[:, k] / scale[:, k]) ** 2))),
            "rms_model_noise_of_J": q(np.sqrt(np.mean((dn[:, k] / scale[:, k]) ** 2))),
            "difference_over_noise": q(np.sqrt(np.mean(d1[:, k] ** 2 / scale[:, k] ** 2) / np.mean(dn[:, k] ** 2 / scale[:, k] ** 2))),
            "information_library": q(F_lib[k], 4), "information_sum_of_bins": q(F_m1[k], 4), "ratio": q(F_m1[k] / F_lib[k], 4),
            "information_of_the_difference": q(T_diff[k]), "information_of_the_model_noise": q(T_noise[k])}
    r = [v["difference_over_noise"] for v in out["known_answer"].values()]
    out["known_answer_summary"] = {"difference_over_noise_range": [min(r), max(r)],
                                   "information_ratio_range": [min(v["ratio"] for v in out["known_answer"].values()), max(v["ratio"] for v in out["known_answer"].values())]}

    def eig(A, B, pr):
        F = A.T @ sla.cho_solve(cho, B)
        return np.sort(np.linalg.eigvalsh(0.5 * (F + F.T) * np.outer(pr, pr)))[::-1]

    def count(lam):
        return {"at_least_9": int(np.sum(lam >= 9)), "at_most_minus_9": int(np.sum(lam <= -9)), "net": int(np.sum(lam >= 9) - np.sum(lam <= -9)),
                "at_least_100": int(np.sum(lam >= 100)), "at_most_minus_100": int(np.sum(lam <= -100)),
                "largest": q(lam[0]), "smallest": q(lam[-1])}

    D = (J1 - J2) / np.sqrt(2.0)
    out["spectra"] = {}
    for s in S.SCALES:
        row = {"cross": count(eig(J1, J2, s * prior)), "one_model": count(eig(J1, J1, s * prior)), "mean_of_two": count(eig(0.5 * (J1 + J2), 0.5 * (J1 + J2), s * prior)),
               "noise_alone": count(eig(D, D, s * prior)), "twelve_library": count(eig(lib, lib, s * prior12)), "by_kind_cross": {}}
        for kind in ("a", "d", "kappa", "eps"):
            sel = np.array([b["kind"] == kind for b in basis])
            row["by_kind_cross"][kind] = dict(count(eig(J1[:, sel], J2[:, sel], s * prior[sel])), n=int(sel.sum()),
                                              noise_alone_at_least_9=int(np.sum(eig(D[:, sel], D[:, sel], s * prior[sel]) >= 9)))
            for m in sorted(set(b["m"] for b in basis if b["kind"] == kind)):
                for odd in (False, True):
                    s2 = np.array([b["kind"] == kind and b["m"] == m and b["odd"] == odd for b in basis])
                    if s2.any() and s == 1.0:
                        c = count(eig(J1[:, s2], J2[:, s2], s * prior[s2]))
                        row["by_kind_cross"][kind]["m{}_{}".format(m, "odd" if odd else "even")] = "{} of {} (minus {})".format(c["at_least_9"], int(s2.sum()), c["at_most_minus_9"])
        out["spectra"]["prior_times_{:.3g}".format(s)] = row
    # the same with a cleaner model noise would need a larger model: how the noise compares with the signal
    out["trace_of_information_in_prior_units"] = {"cross": q(np.sum(eig(J1, J2, prior))), "one_model": q(np.sum(eig(J1, J1, prior))), "noise_alone": q(np.sum(eig(D, D, prior)))}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open(os.path.join(HERE, "read_spectrum.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
