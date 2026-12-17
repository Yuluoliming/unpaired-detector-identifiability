# -*- coding: utf-8 -*-
"""Analysis of the Z truth generator-variation probe (2026-12-09; probe).  Reads perfile/<tag>/*.json written by
ztv_read.py; writes ztv.json and the figure.  Errors: scatter over jobs (each file = one job of 1e6 events),
error of the mean = sd (ddof 1) / sqrt(number of jobs); for R3 the job-by-job difference R1_j - R2_j.
Shifts: variation - reference (ZTG1-r, all 73 files), error = quadrature of the two errors.
Lines of the tests are those of the task text, written before the run; none was changed after seeing a number."""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(H))
FIG = os.path.join(ROOT, "figures", "2026-12-09_z_truth_generator_variations")
CELLS = ["4", "8", "9", "13", "14", "all5"]
VARS = ["F1", "F2", "F3", "F4", "F5", "P1", "P2", "P3", "M1"]
DESC = {"A0": "nominal, new seeds", "F1": "alphaEMorder = 0", "F2": "pTminChgL = 5e-4", "F3": "MEcorrections = off", "F4": "QEDshowerByL = off",
        "F5": "Vincia (model = 2)", "P1": "PDF CTEQ6L1 (8)", "P2": "NNPDF2.3 QCD+QED NNLO (16)", "P3": "NNPDF3.1 QCD+LUXQED NNLO (20)", "M1": "MPI on"}


def load(tag):
    d = "REF" if tag == "REF" else tag
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(H, "perfile", d, "*.json")))]


def readings(R, cell, w):
    """pooled value and error (GeV) of R1, R2, R3 for one cell and weighting from a list of job records"""
    s1 = np.array([r["cells"][cell][w + "_1"] for r in R], dtype=float)   # sw, swm, n
    s2 = np.array([r["cells"][cell][w + "_2"] for r in R], dtype=float)
    j1, j2 = s1[:, 1] / s1[:, 0], s2[:, 1] / s2[:, 0]
    n = len(R)
    out = {}
    for name, job, pooled in (("R1", j1, s1[:, 1].sum() / s1[:, 0].sum()), ("R2", j2, s2[:, 1].sum() / s2[:, 0].sum()),
                              ("R3", j1 - j2, s1[:, 1].sum() / s1[:, 0].sum() - s2[:, 1].sum() / s2[:, 0].sum())):
        out[name] = {"value_GeV": float(pooled), "err_GeV": float(np.std(job, ddof=1) / np.sqrt(n)), "jobs": n}
    out["pairs_R1"] = int(s1[:, 2].sum())
    out["job_values"] = {"R1": j1.tolist(), "R2": j2.tolist()}
    return out


def main():
    S = {t: load(t) for t in ["REF", "A0"] + VARS}
    out = {"label": "probe; settings variations of one generator (PYTHIA 8.318), truth-level window mean of the Z mass; not an uncertainty of the truth",
           "window_GeV": [81, 101], "jobs": {t: len(v) for t, v in S.items()}, "readings": {}, "shifts": {}, "known_answers": {}, "predictions": {}}
    for t, R in S.items():
        if not R:
            continue
        out["readings"][t] = {w: {c: readings(R, c, w) for c in CELLS} for w in ("unw", "wgt")}
    for t in ["A0"] + VARS:
        if t not in out["readings"]:
            continue
        out["shifts"][t] = {}
        for w in ("unw", "wgt"):
            out["shifts"][t][w] = {}
            for c in CELLS:
                a, b = out["readings"][t][w][c], out["readings"]["REF"][w][c]
                d = {}
                for q in ("R1", "R2", "R3"):
                    v = 1e3 * (a[q]["value_GeV"] - b[q]["value_GeV"])
                    e = 1e3 * float(np.hypot(a[q]["err_GeV"], b[q]["err_GeV"]))
                    d[q] = {"shift_MeV": v, "err_MeV": e, "z": v / e}
                out["shifts"][t][w][c] = d
    # known answers
    kz2 = json.load(open(os.path.join(H, "kz2.json")))
    out["known_answers"]["KZ1"] = json.load(open(os.path.join(H, "kz1.json"))) if os.path.exists(os.path.join(H, "kz1.json")) else None
    out["known_answers"]["KZ2"] = {"worst_abs_diff_GeV": kz2["worst_abs_diff_GeV"], "pass": kz2["pass_1e-6"]}
    if "A0" in out["shifts"]:
        z = {c: out["shifts"]["A0"]["unw"][c]["R1"]["z"] for c in CELLS}
        cz = [abs(z[c]) for c in CELLS[:5]]
        ok = abs(z["all5"]) < 3 and max(cz) < 3 and sum(1 for x in cz if x > 2) <= 1
        out["known_answers"]["KZ3"] = {"z_per_cell_and_all5": z, "pass": bool(ok)}
    if "F4" in S and S["F4"]:
        out["known_answers"]["KZ4"] = {"files": len(S["F4"]), "max_abs_m1_minus_m2_GeV": max(r["max_abs_m1_minus_m2"] for r in S["F4"]),
                                       "rows_total": sum(r["rows"] for r in S["F4"]), "rows_equal_1e-9": sum(r["n_equal_1e9"] for r in S["F4"]),
                                       "max_abs_stored_m_minus_mboson_GeV (float32 columns, reported)": max(r["max_abs_stored_m_minus_mboson"] for r in S["F4"])}
        out["known_answers"]["KZ4"]["pass"] = bool(out["known_answers"]["KZ4"]["max_abs_m1_minus_m2_GeV"] < 1e-9)
    # predictions, all five, unweighted
    sh = lambda t, q: out["shifts"][t]["unw"]["all5"][q]["shift_MeV"] if t in out["shifts"] else None
    P = out["predictions"]
    r3n = 1e3 * out["readings"]["REF"]["unw"]["all5"]["R3"]["value_GeV"]
    r3a = 1e3 * out["readings"]["A0"]["unw"]["all5"]["R3"]["value_GeV"] if "A0" in out["readings"] else None
    P["PZ1"] = {"R3_ZTG1r_MeV": r3n, "R3_A0_MeV": r3a, "hit": bool(-400 < r3n < -150)}
    if "F1" in out["shifts"]:
        P["PZ2"] = {"F1_R1_shift_MeV": sh("F1", "R1"), "hit": bool(1 < sh("F1", "R1") < 10)}
    if "F2" in out["shifts"]:
        P["PZ3"] = {"F2_R1_shift_MeV": sh("F2", "R1"), "hit": bool(abs(sh("F2", "R1")) < 2)}
    if "F3" in out["shifts"]:
        P["PZ4"] = {"F3_R1_shift_MeV": sh("F3", "R1"), "hit": bool(abs(sh("F3", "R1")) < 10)}
    if all(t in out["shifts"] for t in ("P1", "P2", "P3")):
        v = {t: sh(t, "R2") for t in ("P1", "P2", "P3")}
        P["PZ5"] = {"R2_shifts_MeV": v, "hit": bool(all(abs(x) < 4 for x in v.values()))}
    if "F5" in out["shifts"]:
        P["PZ6"] = {"F5_R3_shift_MeV": sh("F5", "R3"), "F5_R2_shift_MeV": sh("F5", "R2"), "hit": bool(abs(sh("F5", "R3")) < 8 and abs(sh("F5", "R2")) < 4)}
    if "M1" in out["shifts"]:
        e = out["shifts"]["M1"]["unw"]["all5"]["R1"]
        P["PZ7"] = {"M1_R1_shift_MeV": e["shift_MeV"], "err_MeV": e["err_MeV"], "z": e["z"], "hit": bool(abs(e["z"]) < 3)}
    if all(t in out["shifts"] for t in ("F1", "F2", "P1", "P2", "P3", "F5")):
        pmax = max((abs(sh(t, "R1")) for t in ("P1", "P2", "P3")))
        q = float(np.sqrt(sh("F1", "R1") ** 2 + sh("F2", "R1") ** 2 + pmax ** 2 + sh("F5", "R3") ** 2))
        P["PZ8"] = {"quadrature_MeV": q, "terms_MeV": {"F1_R1": sh("F1", "R1"), "F2_R1": sh("F2", "R1"), "max_P_R1": pmax, "F5_R3": sh("F5", "R3")}, "hit": bool(3 < q < 12)}
    # largest per-cell shift
    big = []
    for t in VARS:
        if t in out["shifts"]:
            for c in CELLS[:5]:
                for q in ("R1", "R2", "R3"):
                    d = out["shifts"][t]["unw"][c][q]
                    big.append((abs(d["shift_MeV"]), t, c, q, d["shift_MeV"], d["err_MeV"]))
    big.sort(reverse=True)
    out["largest_per_cell_shifts_unweighted"] = [{"variation": b[1], "cell": b[2], "reading": b[3], "shift_MeV": b[4], "err_MeV": b[5]} for b in big[:8]]
    for t in out["readings"]:   # drop job lists from the printed json? keep them: small
        pass
    json.dump(out, open(os.path.join(H, "ztv.json"), "w", encoding="utf-8"), indent=1)
    # print
    print("jobs", out["jobs"])
    print("reference unweighted all5: R1 %.4f +- %.4f, R2 %.4f, R3 %.1f MeV" % tuple([out["readings"]["REF"]["unw"]["all5"]["R1"]["value_GeV"], out["readings"]["REF"]["unw"]["all5"]["R1"]["err_GeV"],
          out["readings"]["REF"]["unw"]["all5"]["R2"]["value_GeV"], r3n]))
    for w in ("unw", "wgt"):
        print("== shifts all five, %s (MeV): R1 | R2 | R3" % w)
        for t in ["A0"] + VARS:
            if t in out["shifts"]:
                d = out["shifts"][t][w]["all5"]
                print("%-3s %-34s %+7.2f +- %.2f | %+7.2f +- %.2f | %+7.2f +- %.2f" % (t, DESC[t], d["R1"]["shift_MeV"], d["R1"]["err_MeV"], d["R2"]["shift_MeV"], d["R2"]["err_MeV"], d["R3"]["shift_MeV"], d["R3"]["err_MeV"]))
    print(json.dumps(out["known_answers"], indent=0)[:1500])
    print(json.dumps(out["predictions"], indent=0))
    print(json.dumps(out["largest_per_cell_shifts_unweighted"][:5], indent=0))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    vs = [t for t in ["A0"] + VARS if t in out["shifts"]]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    x = np.arange(len(vs))
    cols = {"4": "#1b9e77", "8": "#d95f02", "9": "#7570b3", "13": "#e7298a", "14": "#66a61e"}
    for k, q in enumerate(("R1", "R2", "R3")):
        a = ax[0, k]
        for w, mk, off, col in (("unw", "o", -0.1, "k"), ("wgt", "s", 0.1, "tab:blue")):
            v = [out["shifts"][t][w]["all5"][q]["shift_MeV"] for t in vs]
            e = [out["shifts"][t][w]["all5"][q]["err_MeV"] for t in vs]
            a.errorbar(x + off, v, yerr=e, fmt=mk, color=col, capsize=3, label="unweighted" if w == "unw" else "weight A x T x U")
        a.axhline(0, color="gray", lw=0.8)
        a.set_title("%s: all five cells" % {"R1": "R1 (mass after radiation)", "R2": "R2 (mass before radiation)", "R3": "R3 = R1 - R2 (radiation's part)"}[q])
        a.set_ylabel("variation - ZTG1-r (MeV)")
        a.grid(alpha=0.3)
        if k == 0:
            a.legend(fontsize=8)
        b = ax[1, k]
        for i, c in enumerate(CELLS[:5]):
            v = [out["shifts"][t]["unw"][c][q]["shift_MeV"] for t in vs]
            e = [out["shifts"][t]["unw"][c][q]["err_MeV"] for t in vs]
            b.errorbar(x + (i - 2) * 0.12, v, yerr=e, fmt="o", ms=4, color=cols[c], capsize=2, label="cell %s" % c)
        b.axhline(0, color="gray", lw=0.8)
        b.set_title("%s: per cell (unweighted)" % q)
        b.set_ylabel("variation - ZTG1-r (MeV)")
        b.grid(alpha=0.3)
        b.set_xticks(x)
        b.set_xticklabels(vs)
        if k == 0:
            b.legend(fontsize=8, ncol=2)
    fig.suptitle("Z truth, window 81-101 GeV: shifts of the mean mass when one setting of our PYTHIA 8.318 generator is changed\n"
                 "(settings variations of one generator, not an uncertainty of the truth; errors = scatter over 1e6-event jobs)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG, "ztv_shifts.png"), dpi=130)


if __name__ == "__main__":
    main()
