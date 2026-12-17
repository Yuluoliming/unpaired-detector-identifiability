# -*- coding: utf-8 -*-
"""Do the trigger's pT steps make the rows of wide pairs respond less than the model says?  (probe; CPU)

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

What is known when this is written (2026-12-03).  In the Z rows the muons' pT is a function of the pair's delta-eta
(pT = M / (2 cosh(delta-eta / 2)): same-side pairs sit at 45 to 48 GeV, opposite-side pairs go down to 13 GeV), so
"the power of pT" is fixed by one comparison only: the charge-odd modulation of wide pairs against that of close
pairs.  The background share explains 0.10 of the excess of the power over 1 and ps_kmeasure.py confirms that share;
the rest (the rows would like k near 7) is not background.

Candidate tested here.  The model's weights A x T x U are evaluated on GENERATOR-level pT (zt_build.py lines 14 to
24) and stay attached to the pairs when the fields move the reconstructed momenta.  In the data the trigger's steps
(17 GeV for the harder muon, 8 GeV for the softer one) act on the RECONSTRUCTED pT.  At fixed directions the mass is
proportional to sqrt(pT+ pT-), so a step in pT is an edge in mass that does not move with the detector's shift: the
row mean follows the shift less.  The wide pairs are the ones with muons at 13 to 21 GeV, on the steps.

Part 1 (selection parity).  For the groups of rows in each class of mean muon pT: the spectra of the harder and of
the softer muon, data (opposite-sign minus 1.5 x same-sign, hard window 81 to 101) against the model (pool pairs at
B, weights A x T x U, the same window).
Part 2 (the size of the mechanism, model only).  A world with steps on the reconstructed pT:
    weight = w x S(pT+, pT-),   S = sigmoid((max - 17) / tau) x sigmoid((min - 8) / tau),   tau = 0.2 GeV.
A small shift is applied to the positive muon, of the charge-odd kind (r' += o x pT / 45, o = +-2e-3) and of the
charge-even kind (r' += e, e = +-1e-3), and the change of each row's window mean is computed twice:
    A  the weights stay as they were at B                (what the model does)
    B  S is evaluated again on the shifted pT            (what a trigger on reconstructed pT does)
R = (change B) / (change A), summed over the rows of a class with the rows' weights.  R = 1: no effect.

Written before the run (probability):
  KT0       the mass recomputed here at B equals the cache's m_off to 1e-9 GeV.
  KT1       with the steps at 1 GeV (no pair near them) R = 1 to 1e-9 in every class.
  PT1 (0.55) data, groups with mean muon pT below 26 GeV: less than 3 percent of the pairs have the harder muon
            below 17 GeV; in the model more than 10 percent do.
  PT2 (0.5) R of the charge-odd shift in that class is between 0.80 and 0.97.
  PT3 (0.7) R in the classes above 32.7 GeV is within 0.01 of 1.
usage: python -B ps_steps.py -> ps_steps.json, ps_steps.npz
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

NE, NP, NBIN = D.NE, D.NP, D.NBIN
NK = NE * NE * NP
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_chain_s1.npz"
CLASSES = ((0.0, 26.0), (26.0, 32.7), (32.7, 38.9), (38.9, 43.8), (43.8, 45.3), (45.3, 200.0))
M_MU = 0.1056583745
LO, HI, TAU = 81.0, 101.0, 0.25
PT_EDGES = np.arange(3.0, 61.0, 1.0)
STEP_HARD, STEP_SOFT, TAU_PT = 17.0, 8.0, 0.2


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def key_of(rows):
    iep, jp, ien, jn = np.unravel_index(rows, (NE, NP, NE, NP))
    return (iep * NE + ien) * NP + (jn - jp) % NP


def class_of_key():
    d = np.load(os.path.join(HERE, "ps_data.npz"))
    kall = key_of(np.arange(NBIN))
    agg = lambda a: np.bincount(kall, weights=a, minlength=NK)
    n0 = agg(d["z_os"][0])
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = (agg(d["z_os"][1]) + agg(d["z_os"][2])) / (2.0 * n0)
    cls = np.full(NK, -1)
    for i, (lo, hi) in enumerate(CLASSES):
        cls[(n0 > 0) & (pt >= lo) & (pt < hi)] = i
    return cls, pt


class Pool:
    def __init__(self):
        z = np.load(CACHE)
        pad = lambda k: np.concatenate([z["par_" + k], [0.0]])
        kap, a_, d_, eps = pad("kappa"), pad("a"), pad("d"), pad("eps")
        self.rp, self.gpt, self.fo, self.fe, self.ch, self.sh = {}, {}, {}, {}, {}, {}
        for s, q in (("p", 1.0), ("n", -1.0)):
            g = z["grp_" + s].astype(np.int64)
            r, c, gpt, ptd, er = (z[k + "_" + s].astype(np.float64) for k in ("r", "c", "gpt", "ptd", "er"))
            corr = g < 4
            x = q * ptd / 45.0
            self.rp[s] = np.where(corr, c + (1.0 + kap[g]) * (r - c) + x * d_[g] + a_[g] - eps[g] / ptd, r)
            self.gpt[s], self.fo[s], self.fe[s] = gpt, np.where(corr, x, 0.0), corr.astype(np.float64)
            self.ch[s], self.sh[s] = np.cosh(er), np.sinh(er)
        self.cdphi, self.w = z["cdphi"].astype(np.float64), z["w"].astype(np.float64)
        self.row, self.m_off = z["row"].astype(np.int64), z["m_off"].astype(np.float64)
        self.n = self.w.size

    def kin(self, dp=0.0):
        """Reconstructed pT of both muons and the mass, the positive muon's r' shifted by dp (array or number)."""
        p1, p2 = self.gpt["p"] / (1.0 + self.rp["p"] + dp), self.gpt["n"] / (1.0 + self.rp["n"])
        mm = M_MU * M_MU
        e1, e2 = np.sqrt(p1 * p1 * self.ch["p"] ** 2 + mm), np.sqrt(p2 * p2 * self.ch["n"] ** 2 + mm)
        m = np.sqrt(np.maximum(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (self.cdphi + self.sh["p"] * self.sh["n"])), 0.0))
        return p1, p2, m


def steps(p1, p2, hard, soft):
    return sig((np.maximum(p1, p2) - hard) / TAU_PT) * sig((np.minimum(p1, p2) - soft) / TAU_PT)


def window(m):
    return sig((m - LO) / TAU) * sig((HI - m) / TAU)


def row_mean(P, w, m):
    ws = w * window(m)
    s0 = np.bincount(P.row, weights=ws, minlength=NBIN)
    s1 = np.bincount(P.row, weights=ws * (m - 91.1876), minlength=NBIN)
    return s0, s1 / np.maximum(s0, 1e-300)


def response(P, cls_row, hard, soft):
    """R per class for the charge-odd and the charge-even shift of the positive muon."""
    p1, p2, m0 = P.kin()
    S0 = steps(p1, p2, hard, soft)
    w0 = P.w * S0
    W, _ = row_mean(P, w0, m0)
    npair = np.bincount(P.row, minlength=NBIN)
    good = (npair >= 200) & (W > 0) & (cls_row >= 0)
    out = {}
    for kind, amp, fac in (("odd", 2e-3, P.fo["p"]), ("even", 1e-3, P.fe["p"])):
        dA, dB = np.zeros(NBIN), np.zeros(NBIN)
        for sgn in (+1.0, -1.0):
            q1, q2, m = P.kin(sgn * amp * fac)
            dA += sgn * row_mean(P, w0, m)[1]
            dB += sgn * row_mean(P, P.w * steps(q1, q2, hard, soft), m)[1]
        rec = []
        for i in range(len(CLASSES)):
            s = good & (cls_row == i)
            a, b = float(np.sum(W[s] * dA[s])), float(np.sum(W[s] * dB[s]))
            rec.append({"rows": int(s.sum()), "weight": float(W[s].sum()), "change_A_GeV": a / max(W[s].sum(), 1e-300), "change_B_GeV": b / max(W[s].sum(), 1e-300),
                        "R": b / a if a != 0 else None, "share_kept_by_steps": float(np.sum(w0[np.isin(P.row, np.flatnonzero(s))]) /
                                                                                 max(np.sum(P.w[np.isin(P.row, np.flatnonzero(s))]), 1e-300))})
        out[kind] = rec
    return out


def spectra(P, cls_key):
    """Harder / softer muon pT per class: data (OS - 1.5 SS) and model, hard window 81 to 101."""
    nb = PT_EDGES.size - 1
    h = {k: np.zeros((len(CLASSES), 2, nb)) for k in ("os", "ss", "model")}

    def fill(arr, cls, pa, pb, w):
        ok = cls >= 0
        for j, v in enumerate((np.maximum(pa, pb), np.minimum(pa, pb))):
            b = np.clip(np.digitize(v[ok], PT_EDGES) - 1, 0, nb - 1)
            arr[:, j, :] += np.bincount(cls[ok] * nb + b, weights=w[ok], minlength=len(CLASSES) * nb).reshape(len(CLASSES), nb)

    for v, m in D.parts("dimuon_pairs_v1", LO, HI, False):
        rows, pp, pn = D.os_rows(v)
        fill(h["os"], cls_key[key_of(rows)], pp, pn, np.ones(m.size))
    for v, m in D.parts("dimuon_pairs_ss_v1", LO, HI, False):
        rows = D.row_of(v["eta1"], v["phi1"], v["eta2"], v["phi2"])
        fill(h["ss"], cls_key[key_of(rows)], v["pt1"], v["pt2"], np.ones(m.size))
    p1, p2, m = P.kin()
    inw = (m >= LO) & (m < HI)
    fill(h["model"], cls_key[key_of(P.row[inw])], p1[inw], p2[inw], P.w[inw])
    return h


def main():
    t0 = time.time()
    cls_key, pt_key = class_of_key()
    cls_row = cls_key[key_of(np.arange(NBIN))]
    P = Pool()
    _, _, m0 = P.kin()
    kt0 = float(np.max(np.abs(m0 - P.m_off)))
    print("KT0: largest difference of the mass at B from the cache's m_off: %.2e GeV -> %s   (%d pairs, %.0f s)" % (kt0, kt0 < 1e-9, P.n, time.time() - t0))
    out = {"label": "probe, sandbox", "steps_GeV": [STEP_HARD, STEP_SOFT], "tau_pt_GeV": TAU_PT, "KT0_GeV": kt0, "classes": [list(c) for c in CLASSES]}

    # ---- part 1
    h = spectra(P, cls_key)
    sig_d = h["os"] - 1.5 * h["ss"]
    below = lambda a, j, edge: a[:, j, : int(np.searchsorted(PT_EDGES, edge))].sum(axis=1) / np.maximum(a[:, j, :].sum(axis=1), 1e-300)
    par = {"data_hard_below_17": below(sig_d, 0, 17.0), "model_hard_below_17": below(h["model"], 0, 17.0),
           "data_soft_below_8": below(sig_d, 1, 8.0), "model_soft_below_8": below(h["model"], 1, 8.0),
           "data_hard_17_to_20": below(sig_d, 0, 20.0) - below(sig_d, 0, 17.0), "model_hard_17_to_20": below(h["model"], 0, 20.0) - below(h["model"], 0, 17.0),
           "data_soft_8_to_10": below(sig_d, 1, 10.0) - below(sig_d, 1, 8.0), "model_soft_8_to_10": below(h["model"], 1, 10.0) - below(h["model"], 1, 8.0)}
    out["parity"] = {k: v.tolist() for k, v in par.items()}
    out["parity"]["OS_pairs"], out["parity"]["SS_pairs"] = h["os"][:, 0, :].sum(axis=1).tolist(), h["ss"][:, 0, :].sum(axis=1).tolist()
    print("\nshare of the pairs, data (OS - 1.5 SS) | model          harder < 17      harder 17-20      softer < 8      softer 8-10")
    for i, (lo, hi) in enumerate(CLASSES):
        print("  mean muon pT %5.1f to %5.1f GeV:   %7.4f | %6.4f   %7.4f | %6.4f   %7.4f | %6.4f   %7.4f | %6.4f"
              % (lo, min(hi, 68.0), par["data_hard_below_17"][i], par["model_hard_below_17"][i], par["data_hard_17_to_20"][i], par["model_hard_17_to_20"][i],
                 par["data_soft_below_8"][i], par["model_soft_below_8"][i], par["data_soft_8_to_10"][i], par["model_soft_8_to_10"][i]))
    np.savez(os.path.join(HERE, "ps_steps.npz"), pt_edges=PT_EDGES, os=h["os"], ss=h["ss"], model=h["model"])

    # ---- part 2
    ka = response(P, cls_row, 1.0, 1.0)
    kt1 = max(abs(r["R"] - 1.0) for kind in ka for r in ka[kind] if r["R"] is not None)
    print("\nKT1: steps at 1 GeV, largest |R - 1| over the classes: %.2e -> %s" % (kt1, kt1 < 1e-9))
    res = response(P, cls_row, STEP_HARD, STEP_SOFT)
    out["KT1"], out["response"] = kt1, res
    print("steps at %g and %g GeV on the reconstructed pT:      rows   share kept    R (charge-odd shift)   R (charge-even shift)" % (STEP_HARD, STEP_SOFT))
    for i, (lo, hi) in enumerate(CLASSES):
        o, e = res["odd"][i], res["even"][i]
        print("  mean muon pT %5.1f to %5.1f GeV:   %5d    %.4f        %.4f                 %.4f" % (lo, min(hi, 68.0), o["rows"], o["share_kept_by_steps"], o["R"], e["R"]))
    out["tests"] = {"KT0": bool(kt0 < 1e-9), "KT1": bool(kt1 < 1e-9),
                    "PT1": bool(par["data_hard_below_17"][0] < 0.03 and par["model_hard_below_17"][0] > 0.10),
                    "PT2": bool(0.80 <= res["odd"][0]["R"] <= 0.97),
                    "PT3": bool(all(abs(res["odd"][i]["R"] - 1.0) < 0.01 for i in (2, 3, 4, 5)))}
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "ps_steps.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
