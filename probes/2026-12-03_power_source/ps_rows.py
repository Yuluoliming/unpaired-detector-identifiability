# -*- coding: utf-8 -*-
"""What is inside the rows in question: the model's composition against the data's (probe; CPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

What is known when this is written (2026-12-03).  ps_power.py, stage "where2": the charge-odd part of the Z rows,
predicted from fields trained on the rows with hard muons, is found at about half its predicted size in the rows
of one eta-configuration (one muon at |eta| 0.6 to 1.2, the other at 1.8 to 2.4 on the opposite side: 0.49 +- 0.13)
and somewhat low in a second (0 to 0.6 with 1.8 to 2.4 opposite: 0.88 +- 0.07); every other configuration reads 1.0
to 1.1, including the same two eta classes on the SAME side.  A curvature bias is linear in pT, so before reading
this as a property of the detector the analysis-side causes are tried.  A row's predicted pattern is an average over
the model's pairs in the row; four things can make that average wrong, and each is compared here between the data
and the model, per configuration, in the hard window 81 to 101 GeV:

  1. the muons' |eta| inside their 0.6-wide class (the field changes sign near |eta| = 1.8; if the data's outer
     muons sat nearer 1.8 than the model's, the row would see less of the field).  Fine cells of 0.1.
  2. the muons' pT (the charge-odd part is proportional to it).
  3. the background share, without the coefficient k: from the shape of the mass spectrum, as ps_kmeasure.py did
     per class (regions 81-86, 86-96, 96-101; f = (s_P - o_P) / (s_P - b_P)).
  4. how much the window mean follows a scale shift.  If every mass is scaled by (1 + delta), the mean of the
     masses inside [a, b] moves by rho x mean x delta with
         rho = 1 - [ b f(b) (b - mean) + a f(a) (mean - a) ] / (N mean)
     (f: the density at the two edges, N: the pairs inside).  A flat spectrum has rho = 0, a narrow peak rho = 1, so
     this one number holds the dilution by background AND a peak that is wider than the model's.  It is computed
     from the data's opposite-sign spectrum directly (no k) and from the model's mixture
     (1 - f) x model + f x same-sign shape, f = 1.5 x SS / OS.  The row window has soft edges (0.25 GeV); the hard
     edges here are an approximation that is the same on both sides.

"data" in 1 and 2 means opposite-sign minus 1.5 x same-sign.  The outer muon of a pair is the one in the higher
|eta| class (the larger |eta| inside a class).

Written before the run (probability):
  KR0       the opposite-sign and same-sign pairs counted here equal ps_steps.json's totals to 1e-9 relative.
  PR1 (0.6) both configurations in question: the mean |eta| of the outer muon, data against model, differs by
            less than 0.02.
  PR2 (0.6) both: the share from the peak region is between 0.5 and 1.6 times 1.5 x SS / OS.
  PR3 (0.5) both: rho of the data over rho of the mixture is between 0.93 and 1.07.
  PR4 (0.6) both: the mean pT of the outer muon, data over model, is within 1.5 percent of 1.
If all four hold, none of these four is the cause.
usage: python -B ps_rows.py -> ps_rows.json, ps_rows.npz
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import ps_data as D  # noqa: E402
import ps_steps as ST  # noqa: E402

LO, HI, K = 81.0, 101.0, 1.5
RNG = ("0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4")
PAIRS = [(a, b) for a in range(4) for b in range(a, 4)]
CONF = ["%s x %s, %s" % (RNG[a], RNG[b], sd) for (a, b) in PAIRS for sd in ("same side", "opposite sides")]
LUT = np.zeros((4, 4), dtype=np.int64)
for _i, (_a, _b) in enumerate(PAIRS):
    LUT[_a, _b] = LUT[_b, _a] = _i
NC = len(CONF)
SUSPECT = ["0.6-1.2 x 1.8-2.4, opposite sides", "0-0.6 x 1.8-2.4, opposite sides"]
PT_EDGES = np.arange(3.0, 62.0, 1.0)
M_EDGES = np.arange(81.0, 101.5, 0.5)
NETA, NPT, NM = 6, PT_EDGES.size - 1, M_EDGES.size - 1
REG = (slice(0, 10), slice(10, 30), slice(30, 40))                  # 81-86, 86-96, 96-101 in bins of 0.5 GeV


class Acc:
    def __init__(self):
        self.n = np.zeros(NC)
        self.eta = np.zeros((2, NC, NETA))                          # outer, inner: cells of 0.1 inside the muon's own class
        self.pt = np.zeros((2, NC, NPT))
        self.mass = np.zeros((NC, NM))
        self.sums = np.zeros((6, NC))                               # |eta_out|, |eta_in|, pT_out, pT_in, m, m^2

    def fill(self, e1, e2, p1, p2, m, w):
        a1, a2 = np.abs(e1), np.abs(e2)
        c1, c2 = np.minimum((a1 / 0.6).astype(np.int64), 3), np.minimum((a2 / 0.6).astype(np.int64), 3)
        conf = LUT[c1, c2] * 2 + ((e1 > 0) != (e2 > 0)).astype(np.int64)
        first = (c1 > c2) | ((c1 == c2) & (a1 >= a2))
        ao, ai, po, pi = np.where(first, a1, a2), np.where(first, a2, a1), np.where(first, p1, p2), np.where(first, p2, p1)
        co, ci = np.maximum(c1, c2), np.minimum(c1, c2)
        self.n += np.bincount(conf, weights=w, minlength=NC)
        for j, (a, c) in enumerate(((ao, co), (ai, ci))):
            cell = np.clip(np.floor((a - 0.6 * c) / 0.1).astype(np.int64), 0, NETA - 1)
            self.eta[j] += np.bincount(conf * NETA + cell, weights=w, minlength=NC * NETA).reshape(NC, NETA)
        for j, p in enumerate((po, pi)):
            b = np.clip(np.digitize(p, PT_EDGES) - 1, 0, NPT - 1)
            self.pt[j] += np.bincount(conf * NPT + b, weights=w, minlength=NC * NPT).reshape(NC, NPT)
        b = np.clip(np.digitize(m, M_EDGES) - 1, 0, NM - 1)
        self.mass += np.bincount(conf * NM + b, weights=w, minlength=NC * NM).reshape(NC, NM)
        for j, v in enumerate((ao, ai, po, pi, m, m * m)):
            self.sums[j] += np.bincount(conf, weights=w * v, minlength=NC)


def rho(h, err2=None):
    """Share of a scale shift that the mean inside [81, 101) follows; h: counts per 0.5 GeV.  Edge densities by a
    straight line through the two bins next to each edge.  Returns (rho, error) with Poisson errors if err2 given."""
    n = h.sum()
    cen = 0.5 * (M_EDGES[:-1] + M_EDGES[1:])
    mean = float(np.sum(h * cen) / n)
    fa, fb = (1.5 * h[0] - 0.5 * h[1]) / 0.5, (1.5 * h[-1] - 0.5 * h[-2]) / 0.5
    ca, cb = LO * (mean - LO) / (n * mean), HI * (HI - mean) / (n * mean)
    r = 1.0 - (cb * fb + ca * fa)
    if err2 is None:
        return float(r), None
    va, vb = (2.25 * err2[0] + 0.25 * err2[1]) / 0.25, (2.25 * err2[-1] + 0.25 * err2[-2]) / 0.25
    return float(r), float(np.sqrt(ca * ca * va + cb * cb * vb))


def main():
    t0 = time.time()
    os_, ss, mod = Acc(), Acc(), Acc()
    for v, m in D.parts("dimuon_pairs_v1", LO, HI, False):
        os_.fill(v["eta1"], v["eta2"], v["pt1"], v["pt2"], m, np.ones(m.size))
    for v, m in D.parts("dimuon_pairs_ss_v1", LO, HI, False):
        ss.fill(v["eta1"], v["eta2"], v["pt1"], v["pt2"], m, np.ones(m.size))
    P = ST.Pool()
    p1, p2, m = P.kin()
    z = np.load(ST.CACHE)
    inw = (m >= LO) & (m < HI)
    mod.fill(z["er_p"][inw], z["er_n"][inw], p1[inw], p2[inw], m[inw], P.w[inw])
    ref = json.load(open(os.path.join(HERE, "ps_steps.json"), encoding="utf-8"))["parity"]
    kr0 = max(abs(os_.n.sum() - sum(ref["OS_pairs"])) / sum(ref["OS_pairs"]), abs(ss.n.sum() - sum(ref["SS_pairs"])) / sum(ref["SS_pairs"]))
    print("KR0: pairs counted here against ps_steps.json: OS %.0f, SS %.0f, largest relative difference %.2e -> %s   (%.0f s)"
          % (os_.n.sum(), ss.n.sum(), kr0, kr0 < 1e-9, time.time() - t0))
    out = {"label": "probe, sandbox", "k": K, "window": [LO, HI], "KR0": kr0, "configurations": []}
    print("\nconfiguration                          OS pairs  1.5 SS/OS | share from the peak region | mean |eta| outer: data, model, diff | pT outer d/m  pT inner d/m | var d/m | rho data          rho mixture  ratio")
    cen = 0.5 * (M_EDGES[:-1] + M_EDGES[1:])
    for c in range(NC):
        No, Ns, Nm = os_.n[c], ss.n[c], mod.n[c]
        if No < 2000 or Nm <= 0:
            out["configurations"].append({"name": CONF[c], "OS": float(No)})
            continue
        f_est, Nsub = K * Ns / No, No - K * Ns
        sub = lambda j: (os_.sums[j, c] - K * ss.sums[j, c]) / Nsub
        e_d, e_m = sub(0), mod.sums[0, c] / Nm
        pto, pti = sub(2) / (mod.sums[2, c] / Nm), sub(3) / (mod.sums[3, c] / Nm)
        var_d = sub(5) - sub(4) ** 2
        var_m = mod.sums[5, c] / Nm - (mod.sums[4, c] / Nm) ** 2
        # the share from the mass shape
        o, b, s = os_.mass[c], ss.mass[c], mod.mass[c]
        oR, bR, sR = (np.array([h[r].sum() for r in REG]) / h.sum() for h in (o, b, s))
        fR = (sR - oR) / (sR - bR)
        eo, eb = np.sqrt(oR * (1 - oR) / No), np.sqrt(bR * (1 - bR) / max(Ns, 1.0))
        efR = np.sqrt((eo / (sR - bR)) ** 2 + (fR * eb / (sR - bR)) ** 2)
        # the response of the window mean
        r_d, r_de = rho(o, o)
        mix = (1.0 - f_est) * s / s.sum() + f_est * b / b.sum()
        r_m, _ = rho(mix)
        r_s, _ = rho(s)
        eta_d = (os_.eta[0, c] - K * ss.eta[0, c]) / Nsub
        eta_m = mod.eta[0, c] / Nm
        rec = {"name": CONF[c], "OS": float(No), "SS": float(Ns), "share_same_sign": float(f_est), "share_from_peak": float(fR[1]), "share_from_peak_err": float(efR[1]),
               "share_from_low": float(fR[0]), "share_from_high": float(fR[2]), "eta_outer_data": float(e_d), "eta_outer_model": float(e_m),
               "eta_inner_data": float(sub(1)), "eta_inner_model": float(mod.sums[1, c] / Nm), "pt_outer_data_over_model": float(pto), "pt_inner_data_over_model": float(pti),
               "pt_outer_data": float(sub(2)), "pt_inner_data": float(sub(3)), "var_data_over_model": float(var_d / var_m), "mean_mass_data": float(sub(4)),
               "mean_mass_model": float(mod.sums[4, c] / Nm), "rho_data": r_d, "rho_data_err": r_de, "rho_mixture": r_m, "rho_signal_only": r_s,
               "rho_ratio": r_d / r_m, "eta_outer_cells_data": eta_d.tolist(), "eta_outer_cells_model": eta_m.tolist(),
               "mass_data_minus_mixture_chi2": float(np.sum((o - No * mix) ** 2 / np.maximum(No * mix, 1.0)))}
        out["configurations"].append(rec)
        print("  %-36s %8.0f   %.4f   |   %.4f +- %.4f          |   %.4f  %.4f  %+.4f           |   %.4f       %.4f     | %.3f  | %.4f +- %.4f   %.4f     %.3f %s"
              % (CONF[c], No, f_est, fR[1], efR[1], e_d, e_m, e_d - e_m, pto, pti, var_d / var_m, r_d, r_de, r_m, r_d / r_m, "<-" if CONF[c] in SUSPECT else ""))
    sus = [r for r in out["configurations"] if r["name"] in SUSPECT]
    out["tests"] = {"KR0": bool(kr0 < 1e-9),
                    "PR1": bool(all(abs(r["eta_outer_data"] - r["eta_outer_model"]) < 0.02 for r in sus)),
                    "PR2": bool(all(0.5 <= r["share_from_peak"] / r["share_same_sign"] <= 1.6 for r in sus)),
                    "PR3": bool(all(0.93 <= r["rho_ratio"] <= 1.07 for r in sus)),
                    "PR4": bool(all(abs(r["pt_outer_data_over_model"] - 1.0) < 0.015 for r in sus))}
    print("\nouter muon's |eta| inside its class, share per cell of 0.1 (data | model):")
    for r in out["configurations"]:
        if "eta_outer_cells_data" in r and ("1.8-2.4" in r["name"]) and ("0-0.6 x" in r["name"] or "0.6-1.2 x" in r["name"]):
            print("  %-36s %s" % (r["name"], "  ".join("%.3f|%.3f" % (a, b) for a, b in zip(r["eta_outer_cells_data"], r["eta_outer_cells_model"]))))
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_rows.json"), "w", encoding="utf-8"), indent=1)
    np.savez(os.path.join(HERE, "ps_rows.npz"), m_edges=M_EDGES, pt_edges=PT_EDGES, **{"%s_%s" % (n, k): getattr(a, k) for n, a in (("os", os_), ("ss", ss), ("model", mod))
                                                                                         for k in ("n", "eta", "pt", "mass", "sums")})


if __name__ == "__main__":
    main()
