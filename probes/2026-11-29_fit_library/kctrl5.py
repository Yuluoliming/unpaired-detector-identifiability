"""kctrl5.py -- can the same-sign template's own scatter predict the control rows?

The control rows are the same-sign template scaled by (k0 + k1 x) and compared with the
opposite-sign data.  Their chi2 per row is 1.234 on J/psi and 1.097 on Z (kctrl.json).
Two explanations are on the table:

  (A) per-bin over-dispersion of the template.  The template is a finite same-sign
      sample, so bin i carries its own statistical fluctuation; if that fluctuation is
      larger than Poisson by a factor rho, the residual variance is dc + rho k^2 sc
      while the fit divides by dc + k^2 sc.
  (B) a smooth mis-modelling of the control spectrum: the linear-in-x model leaves a
      smooth residual that a straight line cannot absorb.

They differ in what they predict for *coarser* bins (kctrl4).  For (A) the relative
over-dispersion is unchanged by merging f neighbouring bins (Var and mean both scale f),
so chi2 per row stays put and the total excess falls like 1/f.  For (B) the mismatch is
a smooth function, so merging multiplies its chi2 by f: the total excess stays constant
and chi2 per row grows like f.

This script does two things, neither of which fits anything to the data:

  1. measures rho cell by cell from the template alone (kctrl3.dispersion, i.e. from
     sc_i - (sc_{i-1} + sc_{i+1})/2), and turns it into a prediction
         chi2_c / ndf_c = mean_i (dc_i + rho_c kv_i^2 sc_i) / (dc_i + kv_i^2 sc_i)
     with kv_i = k0 + k1 x_i at the adopted solution;
  2. re-expresses kctrl4's f = 1, 2, 4 runs as total excess units and compares their
     fall-off with the two hypotheses.

Predictions (written before the run):
  P1  J/psi: the rho prediction lands within 2 sigma of the observed control chi2 in the
      four cells with rho > 1.5 (2, 3, 8, 17), and the total lands within 10%.
  P2  Z: the rho prediction misses low -- the observed excess is more than 2 sigma above
      it in at least two of the five cells, and the Z totals do not fall like 1/f.
  P3  the fall-off separates them: J/psi's total excess at f = 4 is below 0.4 of its f = 1
      value, Z's is above 0.6.
  P4  with rho = 1 the prediction is 1.00 for every cell (no free parameter), and it misses
      J/psi's total by more than 3 sigma -- i.e. the excess is not a fluctuation of the
      data alone.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE,
           os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kfit as K
import kctrl3 as K3


def main():
    ctrl = json.load(open(os.path.join(HERE, "kctrl.json"), encoding="utf-8"))
    four = json.load(open(os.path.join(HERE, "kctrl4.json"), encoding="utf-8"))
    recs_all = K.layer_arrays()
    rep = {}
    for res in ("J", "Z"):
        recs = recs_all[res]
        data = K.data_four(res)
        cells = ctrl[res]["cells"]
        entry = {"cells": {}, "tot": {}}
        obs_tot = pred_tot = pred1_tot = 0.0
        var_pred_tot = 0.0
        xs, ys, zs = [], [], []
        for k, c in enumerate(K.CELLS[res]):
            rec = recs[k]
            data[c]["dc"] = rec["dc"]
            e = cells[str(c)]
            k0, k1 = e["k0"], e["k1"]
            kv = k0 + k1 * np.asarray(rec["xc"], float)
            dc = np.asarray(data[c]["dc"], float)
            sc = np.asarray(rec["sc"], float)
            w = np.maximum(kv, 0.0) ** 2 * sc
            rho, n_i = K3.dispersion(np.asarray(sc, float), np.asarray(rec["xc"], float))
            sd_rho = float(np.sqrt(2.0 / max(n_i, 1)))
            frac = float(np.mean(w / (dc + w)))
            pred_row = 1.0 + (rho - 1.0) * frac
            ndf = int(e["ctrl_ndf"])
            pred = pred_row * ndf
            sd_pred = ndf * frac * sd_rho
            sd_obs = float(np.sqrt(2.0 * ndf))
            z = (e["ctrl"] - pred) / np.sqrt(sd_obs ** 2 + sd_pred ** 2)
            entry["cells"][str(c)] = {
                "rho": rho, "sd_rho": sd_rho, "n_bins_disp": int(n_i),
                "k0": k0, "k1": k1, "ndf": ndf, "obs": e["ctrl"], "obs_per_row": e["ctrl"] / ndf,
                "pred": pred, "pred_per_row": pred_row, "pred1_per_row": 1.0,
                "sd_obs": sd_obs, "sd_pred": sd_pred, "z_rho": float(z),
                "frac": frac,
            }
            obs_tot += e["ctrl"]
            pred_tot += pred
            pred1_tot += ndf
            var_pred_tot += sd_pred ** 2
            xs.append(pred_row - 1.0)
            ys.append(e["ctrl"] / ndf - 1.0)
            zs.append(str(c))
        ndf_tot = int(round(pred1_tot))
        sd_obs_tot = float(np.sqrt(2.0 * ndf_tot))
        entry["tot"] = {
            "ndf": ndf_tot, "obs": obs_tot, "pred": pred_tot, "pred1": pred1_tot,
            "obs_per_row": obs_tot / ndf_tot, "pred_per_row": pred_tot / ndf_tot,
            "z_rho": float((obs_tot - pred_tot) / np.sqrt(sd_obs_tot ** 2 + var_pred_tot)),
            "z_poisson": float((obs_tot - pred1_tot) / sd_obs_tot),
            "excess_units": obs_tot - ndf_tot,
            "excess_over_poisson_sigma": float((obs_tot - ndf_tot) / sd_obs_tot),
            "corr_pred_obs_excess": float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else 0.0,
        }
        # f-scaling of the total excess, from kctrl4
        fs, exc, sd_exc = [], [], []
        for f in ("1", "2", "4"):
            e4 = four[res]["f"][f]["ctrl"]
            nd = four[res]["f"][f]["ctrl_rows"]
            fs.append(int(f))
            exc.append(e4 - nd)
            sd_exc.append(float(np.sqrt(2.0 * nd)))
        e1 = exc[0]
        entry["fscale"] = {
            "f": fs, "excess_units": exc, "sd": sd_exc,
            "ratio_to_f1": [exc[i] / e1 if e1 else 0.0 for i in range(len(fs))],
            "pred_scatter": [e1 / f for f in fs],
            "pred_mismatch": [e1 for f in fs],
            "z_scatter": [float((exc[i] - e1 / fs[i]) / sd_exc[i]) for i in range(len(fs))],
            "z_mismatch": [float((exc[i] - e1) / sd_exc[i]) for i in range(len(fs))],
        }
        rep[res] = entry
        print("== %s: control %.1f / %d = %.3f" % (res, obs_tot, ndf_tot, obs_tot / ndf_tot))
        print("   predicted from rho: %.1f (%.3f/row)  z_rho %+.2f   |  rho=1: %.3f/row  z %+.2f"
              % (pred_tot, pred_tot / ndf_tot, entry["tot"]["z_rho"], 1.0, entry["tot"]["z_poisson"]))
        print("   corr(predicted excess, observed excess) %+.2f" % entry["tot"]["corr_pred_obs_excess"])
        for c in K.CELLS[res]:
            v = entry["cells"][str(c)]
            print("   cell %2d rho %.2f+-%.2f  k0 %6.2f  ndf %3d  obs %.3f  pred %.3f  z %+5.2f"
                  % (c, v["rho"], v["sd_rho"], v["k0"], v["ndf"], v["obs_per_row"], v["pred_per_row"],
                     v["z_rho"]))
        f = entry["fscale"]
        print("   f-scale: excess units %s  sd %s" % ([round(x, 1) for x in f["excess_units"]],
                                                      [round(x, 1) for x in f["sd"]]))
        print("            ratio to f=1 %s   z(1/f) %s   z(flat) %s"
              % ([round(x, 2) for x in f["ratio_to_f1"]],
                 [round(x, 2) for x in f["z_scatter"]], [round(x, 2) for x in f["z_mismatch"]]),
              flush=True)
    json.dump(rep, open(os.path.join(HERE, "kctrl5.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kctrl5.json")


if __name__ == "__main__":
    main()
