"""Which derivative shape the eight J/psi window-mean residuals follow.

The residual per cell, m_data - m_pred, is +0.43, -0.55, +1.37, -1.03, +1.17, -1.56, +1.17, -2.46 MeV
in the cell order 2,3,7,8,12,13,17,18, which is ipt 2,3,2,3,2,3,2,3 of the four |eta| rows: the sign is the
pT bin index in every row.  The model's own window mean has the same ordering, with a 3.3 MeV split between
ipt 2 and ipt 3, the data 1.1 MeV.  This probe asks which of the twelve model responses has that shape:
write r = alpha + beta_k * d(mean)/d(theta_k) and report beta_k in units of the fitted sigma_k of the data
fit, plus the chi2 of the two-parameter fit.  The energy-loss shape is d(mean)/d(eps) (index 5, 11).

Run before looking: P1 the eps_g0 shape alone explains the alternating pattern (chi2/dof < 3)  (0.4);
P2 the best single shape is eps_g0 or s_g0, not a_g0                                          (0.6);
P3 the coefficient of that shape is larger than 1 sigma of the fitted parameter                (0.7).
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
                os.path.join(ROOT, "task_book", "G3_payload"),
                os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")]
import kfit as KF

def main():
    recs = KF.layer_arrays()["J"]
    base, der, S = KF.model("J")
    sol = json.load(open(os.path.join(HERE, "data_fit_floor_J_v5.json"), encoding="utf-8"))
    par = np.array(sol["par"], float)
    sig = np.array(sol["sigma_sol"], float)
    km = json.load(open(os.path.join(HERE, "kmean.json"), encoding="utf-8"))["cells"]
    cells = KF.CELLS["J"]
    r = np.array([km[str(c)]["residual_MeV"] for c in cells])
    sdr = np.array([km[str(c)]["sd_mean"] for c in cells]) * 1e3
    shapes = {KF.NAMES[k]: np.array([der[c][k]["mean"] for c in cells]) * 1e3 for k in range(12)}
    out = {"par": {KF.NAMES[k]: float(par[k]) for k in range(12)},
           "sigma": {KF.NAMES[k]: float(sig[k]) for k in range(12)},
           "residual_MeV": r.tolist(), "sd_MeV": sdr.tolist(), "shapes": {}, "fits": {}}
    kinv = np.array([km[str(c)]["sd_var"] for c in cells])
    print("par: " + "  ".join("%s %.4g+/-%.2g" % (KF.NAMES[k], par[k], sig[k]) for k in range(12)))
    print("cell  " + "  ".join("%9d" % c for c in cells))
    print("r     " + "  ".join("%+9.2f" % v for v in r))
    print("sd    " + "  ".join("%9.2f" % v for v in sdr))
    A = np.column_stack([np.ones(len(cells))])
    best = None
    for name, s in shapes.items():
        out["shapes"][name] = s.tolist()
        X = np.column_stack([np.ones(len(cells)), s])
        W = np.diag(1.0 / np.maximum(sdr, 1e-9) ** 2)
        XtW = X.T @ W
        cov = np.linalg.inv(XtW @ X)
        beta = cov @ (XtW @ r)
        resid = r - X @ beta
        chi2 = float(resid @ W @ resid)
        dof = len(cells) - 2
        k = KF.NAMES.index(name)
        out["fits"][name] = {"alpha_MeV": float(beta[0]), "beta_MeV_per_unit": float(beta[1]),
                             "beta_over_sigma": float(beta[1] / sig[k]),
                             "chi2": chi2, "dof": dof, "chi2_per_dof": chi2 / dof}
        print("%-8s alpha %+7.2f  beta %+10.3g  (beta/sigma %+7.2f)  chi2/dof %6.2f"
              % (name, beta[0], beta[1], beta[1] / sig[k], chi2 / dof))
        if best is None or chi2 / dof < best[1]:
            best = (name, chi2 / dof, beta[1] / sig[k])
    out["best"] = {"shape": best[0], "chi2_per_dof": best[1], "beta_over_sigma": best[2]}
    out["predictions"] = {"P1": bool(out["fits"]["eps_g0"]["chi2_per_dof"] < 3.0),
                          "P2": bool(best[0] in ("eps_g0", "s_g0")),
                          "P3": bool(abs(out["fits"][best[0]]["beta_over_sigma"]) > 1.0)}
    print("best", best, "P1", out["predictions"]["P1"], "P2", out["predictions"]["P2"],
          "P3", out["predictions"]["P3"])
    json.dump(out, open(os.path.join(HERE, "kmean2.json"), "w"), indent=1)
    print("wrote kmean2.json")

if __name__ == "__main__":
    main()