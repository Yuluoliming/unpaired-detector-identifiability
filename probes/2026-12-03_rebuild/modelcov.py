# -*- coding: utf-8 -*-
"""The rows' errors with the model's own measured uncertainties in them (Ziqing, 2026-12-03: "放进去").

This departs from the frozen pre-registration 6 ("the model's fluctuation enters the result's error, not the
fit's weights", ruling of 2026-11-22): deviation D3, recorded in NOTE.md.  Only measured inputs are added; nothing
is read from the fit's residuals.  No existing file is edited: bg_like.window_cov and kbase.sd_of are wrapped.

Base: jointrefit.py's V4 (new J/psi table, no floor on any mean row, charge variance measured in the data's
window).  Then, one at a time:

  V5  control rows: the same-sign template's count noise k^2 * sc is multiplied by rho_c, the template's own
      bin-to-bin dispersion relative to Poisson, measured from the template alone with the second difference
          r_i = sc_i - (sc_{i-1} + sc_{i+1}) / 2,   rho_c = sum r_i^2 / sum (sc_i + (sc_{i-1} + sc_{i+1}) / 4),
      inside each control band; rho_c = max(1, measured) (a count cannot be less noisy than Poisson).
      Applied to the pass-two (frozen) denominators, which set the estimate and its errors.
  V6  window rows of J/psi: plus the model's sampling error of the window mean, variance and mean charge
      (jtc_extras.json -> cells) and the derivative table's noise sum_k theta_k^2 ((even - odd) / 2)^2
      (jtc_extras.json -> even_odd), at the theta where the whiteners are frozen.  Diagonal.
  V7  window rows of J/psi: plus the weight choice below the steps, delta = W2 - W1 at theta = 0
      (jtc_w2_base.json), as delta delta^T inside each cell (not correlated across cells: each cell is left
      free to use its own share of the difference, which is more permissive than one common amplitude).
Z's window rows get no model term here: the weighted Z table is still being compiled.

Known answers, written before the run (2026-12-03):
  K0  V4 through this script: chi2 716.8955 to 1e-3 (jointrefit.json).
  K1  rho_c reproduces the record of 2026-11-29: J/psi cells 2, 3, 8, 17 between 1.4 and 2.0, the other four
      J/psi cells and the Z cells between 0.6 and 1.25.
Predictions (probability):
  M1 (0.7)  V5: chi2 per row of the J/psi control rows between 0.95 and 1.15, of the Z control rows 0.95 to 1.12.
  M2 (0.6)  V6 against V5: the J/psi mean rows' chi2 drops by between 10 and 45 per cent.
  M3 (0.6)  V7: the J/psi mean rows are below 2.0 per row.
  M4 (0.5)  V7: the J/psi variance rows are between 1.0 and 3.0 per row.
  M5 (0.6)  V7: total chi2 between 500 and 580.
  M6 (0.6)  V7: rho of a_g0 and a_g1 stay below 0.08; (0.5) sigma(kappa_g0), sigma(kappa_g1) grow by 1.2 to 2.
  M7 (0.5)  V7: the Z charge rows stay above 3 per row.
Changed after the first run (kept as modelcov_run1_ratio_of_sums.json): K1 failed.  The formula above (a ratio
of sums) gave 1.30 for J/psi cell 3 where the record has 1.64.  The record's index (kctrl3.dispersion) is the
MEAN OF THE PER-BIN RATIOS r_i^2 / (sc_i + (sc_{i-1} + sc_{i+1}) / 4), runs of at least five bins.  That one is
used from here on, for two reasons that do not depend on this fit's outcome: it is the estimator whose
prediction of the control rows' chi2 was checked on 2026-11-29 (kctrl4.py: 380.7 predicted, 395.0 observed),
and a row's chi2 is itself a per-bin ratio, so the mean of ratios is the factor that brings chi2 per row to 1.
K1 now reads: every rho_c equals kctrl3.json's stored index to 1e-9.  The predictions M1 to M7 stand as written.
usage: python -B modelcov.py  -> modelcov.json   (probe, sandbox; the baseline kbase1.json is not touched)
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chi2_blocks as CB  # noqa: E402
import jointrefit as JR  # noqa: E402

KC, K1, KB, KF, RES = JR.KC, JR.K1, JR.KB, JR.KF, JR.RES
import kctrl3 as KC3  # noqa: E402  (the record's dispersion index)
L = KF.L
TDIR = os.path.dirname(JR.TABLE)
EXTRA = json.load(open(os.path.join(TDIR, "jtc_extras.json"), encoding="utf-8"))
W1 = json.load(open(JR.TABLE, encoding="utf-8"))["theta0"]
W2 = json.load(open(os.path.join(TDIR, "jtc_w2_base.json"), encoding="utf-8"))["theta0"]
QTY = ("mean", "var", "charge")
MTAB, RHO = {}, {}
SW = {"model": False, "rho": False}
INNER = L.window_cov            # kcharge's wrapper (measured charge variance when its MODE is on)
SD_ORIG = KB.sd_of


def window_cov(rec, *a, **k):
    C = np.array(INNER(rec, *a, **k), float)
    if SW["model"] and id(rec) in MTAB:
        C = C + MTAB[id(rec)]
    return C


def sd_of(x, ctx):
    out = SD_ORIG(x, ctx)
    if not SW["rho"]:
        return out
    for res in RES:
        theta, Lr, per = KF.unpack(KB.block_par(x, res), res)
        for k, c in enumerate(KF.CELLS[res]):
            rec = ctx[res]["recs"][k]
            N_m, N_c, k0, k1 = per[c]
            kv = np.maximum(k0 + k1 * rec["xc"], 0.0)
            out[res][k] = np.sqrt(out[res][k] ** 2 + (RHO[id(rec)] - 1.0) * kv ** 2 * rec["sc"])
    return out


L.window_cov = window_cov
KB.sd_of = sd_of


def dispersion(rec):
    return float(KC3.dispersion(np.asarray(rec["sc"], float), np.asarray(rec["xc"], float))[0])


def dispersion_ratio_of_sums(rec):
    xc, sc = np.asarray(rec["xc"], float), np.asarray(rec["sc"], float)
    d = np.diff(xc)
    cut = np.flatnonzero(d > 1.5 * np.median(d))
    bands = np.split(np.arange(xc.size), cut + 1)
    num = den = 0.0
    for b in bands:
        if b.size < 3:
            continue
        s = sc[b]
        r = s[1:-1] - 0.5 * (s[:-2] + s[2:])
        num += float(r @ r)
        den += float(np.sum(s[1:-1] + 0.25 * (s[:-2] + s[2:])))
    return num / den


def model_cov(c, theta, parts):
    """4 x 4 (count, mean, variance, charge) for J/psi cell c; parts in {'sampling', 'derivative', 'weight'}."""
    M = np.zeros((4, 4))
    s = EXTRA["cells"][str(c)]
    if "sampling" in parts:
        M[1, 1] += (s["err_mean_MeV"] * 1e-3) ** 2
        M[2, 2] += s["err_var"] ** 2
        M[3, 3] += s["err_charge"] ** 2
    if "derivative" in parts:
        for j, q in enumerate(QTY):
            v = 0.0
            for k, nm in enumerate(KF.NAMES):
                e = EXTRA["even_odd"][nm][q][str(c)]
                v += theta[k] ** 2 * (0.5 * (e["even"] - e["odd"])) ** 2
            M[j + 1, j + 1] += v
    if "weight" in parts:
        dl = np.array([0.0] + [W2[str(c)][q] - W1[str(c)][q] for q in QTY])
        M += np.outer(dl, dl)
    return M


def run(x0, rho, parts):
    os.environ["KF_J_MODEL"] = JR.TABLE
    for r in RES:
        KF.MEAN_FLOOR[r] = 0.0
    ctx = K1.context(prior_once=True)
    RHO.clear()
    info = {}
    for i, res in enumerate(RES):
        for k, c in enumerate(KF.CELLS[res]):
            rec = ctx[res]["recs"][k]
            m = dispersion(rec)
            info["%s %d" % ("Z" if i == 0 else "J", c)] = m
            RHO[id(rec)] = max(1.0, m)
    SW["rho"] = rho
    x = x0
    for _ in range(2):
        KC.TABLE.clear()
        KC.MODE["on"] = False
        SW["model"] = False
        KC.measured(ctx, x)
        KC.MODE["on"] = True
        MTAB.clear()
        if parts:
            for k, c in enumerate(KF.CELLS[RES[1]]):
                MTAB[id(ctx[RES[1]]["recs"][k])] = model_cov(c, x[:12], parts)
        SW["model"] = bool(parts)
        KB.refreeze(x, ctx)
        o = K1.two_pass(x, ctx)
        x = o["x2"]
    r = KB.r_of(x, ctx)
    b, n = CB.blocks(ctx)
    KC.MODE["on"] = False
    SW["model"] = SW["rho"] = False
    blocks = {k: [float(r[v] @ r[v]), len(v)] for k, v in b.items()}
    return {"chi2": float(r @ r), "nrow": int(n), "iters": o["iters"], "theta": x[:12].tolist(),
            "sigma": o["sigma"][:12].tolist(), "par": x.tolist(), "blocks": blocks,
            "mean_rows_J": r[b["J mean"]].tolist(), "var_rows_J": r[b["J variance"]].tolist(),
            "charge_rows_Z": r[b["Z charge"]].tolist()}, info


def main():
    kj = json.load(open(os.path.join(JR.FIT, "kjoint.json"), encoding="utf-8"))
    ref = json.load(open(os.path.join(HERE, "jointrefit.json"), encoding="utf-8"))["variants"]["V4"]["second"]
    x0 = np.array(kj["par"], float)
    prior = np.array(KF.PRIOR, float)
    V = [("V4", False, ()), ("V5", True, ()), ("V6", True, ("sampling", "derivative")),
         ("V7", True, ("sampling", "derivative", "weight"))]
    out = {"names": list(KF.NAMES), "variants": {}}
    for tag, rho, parts in V:
        o, info = run(x0, rho, parts)
        o["rho"] = (np.array(o["sigma"]) / prior).tolist()
        o["theta_over_prior"] = (np.array(o["theta"]) / prior).tolist()
        out["variants"][tag] = o
        out["dispersion"] = info
        bl = o["blocks"]
        print("%s chi2 %.3f | per row: Zc %.2f Jc %.2f | Zmean %.2f Jmean %.2f | Zvar %.2f Jvar %.2f | Zq %.2f Jq %.2f"
              % (tag, o["chi2"], *[bl[k][0] / bl[k][1] for k in ("Z control", "J control", "Z mean", "J mean",
                                                                  "Z variance", "J variance", "Z charge", "J charge")]),
              flush=True)
        print("    theta/prior " + " ".join("%+.2f" % v for v in o["theta_over_prior"]), flush=True)
        print("    rho         " + " ".join("%.3f" % v for v in o["rho"]), flush=True)
    print("dispersion " + " ".join("%s:%.2f" % kv for kv in out["dispersion"].items()), flush=True)
    v = out["variants"]
    pr = lambda t, k: v[t]["blocks"][k][0] / v[t]["blocks"][k][1]
    d = out["dispersion"]
    st = json.load(open(os.path.join(JR.FIT, "kctrl3.json"), encoding="utf-8"))["dispersion"]
    stored = {"%s %d" % (("Z" if r == RES[0] else "J"), e["cell"]): e["index"] for r in st for e in st[r]}
    k1 = max(abs(d[k] - stored[k]) for k in d)
    s4, s7 = np.array(v["V4"]["sigma"]), np.array(v["V7"]["sigma"])
    drop = 1 - v["V6"]["blocks"]["J mean"][0] / v["V5"]["blocks"]["J mean"][0]
    out["tests"] = {
        "K0": bool(abs(v["V4"]["chi2"] - ref["chi2_2"]) < 1e-3),
        "K1": bool(k1 < 1e-9), "K1_max_diff": float(k1),
        "M1": bool(0.95 <= pr("V5", "J control") <= 1.15 and 0.95 <= pr("V5", "Z control") <= 1.12),
        "M2": bool(0.10 <= drop <= 0.45), "M2_drop": float(drop),
        "M3": bool(pr("V7", "J mean") < 2.0), "M4": bool(1.0 <= pr("V7", "J variance") <= 3.0),
        "M5": bool(500 <= v["V7"]["chi2"] <= 580),
        "M6a": bool(v["V7"]["rho"][0] < 0.08 and v["V7"]["rho"][6] < 0.08),
        "M6b": bool(1.2 <= s7[1] / s4[1] <= 2.0 and 1.2 <= s7[7] / s4[7] <= 2.0),
        "M7": bool(pr("V7", "Z charge") > 3.0)}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "modelcov.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
