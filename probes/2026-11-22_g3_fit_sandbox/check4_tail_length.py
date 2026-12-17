# -*- coding: utf-8 -*-
"""Sandbox walk of the rewritten out-of-family form (c) of pre-registration 6.7 (2026-11-25).  Sandbox numbers,
not quotable.

Form (c): for a muon whose residual is more than three core half-widths from the kernel centre, the excess is
multiplied by (1 + t).  New rule for the amplitude: t_measured = (median excess of the full simulation) /
(median excess of the kernel) - 1, per |eta| group, from the muons of world F.  Reported besides: t_2, the
smallest common t at which the most shifted parameter is two errors away in the noise-free refit.

Expected, written before the first run:
  t_measured between -0.10 and +0.10 in both groups; chi2 increment at t_measured below 2; largest shift below
  0.3 errors; t_2 between 2 and 10 if it exists (even odds that the shift saturates below 2).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_sandbox3 as R  # noqa: E402

G3 = R.G3
OUT = os.path.join(R.PARTS, "tail_length.json")


def median_excess(ch, hw):
    f = R.G.fsh()
    g = f.group4(ch["eta"])
    g2, d, ok = np.minimum(g // 2, 1), ch["r"] - ch["center"], (ch["r"] > -1.5) & (g < 4)
    out, n = [], []
    for k in (0, 1):
        ex = np.abs(d[ok & (g2 == k)]) - 3.0 * hw[k]
        ex = ex[ex > 0.0]
        out.append(float(np.median(ex)))
        n.append(int(ex.size))
    return np.array(out), n


def form_c(t, hw):
    """Form (c) with one t per group (g3fit3.make_form takes one number for both groups)."""
    t = np.broadcast_to(np.asarray(t, dtype=np.float64), (2,))

    def form(ch):
        f = R.G.fsh()
        r, c = ch["r"], ch["center"]
        g = f.group4(ch["eta"])
        act, g2 = (r > -1.5) & (g < 4), np.minimum(g // 2, 1)
        d, lim = r - c, 3.0 * np.asarray(hw)[g2]
        ex = np.abs(d) - lim
        new = np.where(ex > 0.0, c + np.sign(d) * (lim + (1.0 + t[g2]) * ex), r)
        return np.where(act, new, r)
    return form


def main():
    G3.setup(R.THREADS)
    cfg = R.load_cfg("K")
    P = R.pools()
    used, err = cfg["used"], cfg["err"]
    F = G3.sub_pool(P["Z"], P["Z"]["inF"])
    idx = np.arange(F["n"])
    ck = G3.make_chunk("Z", F, idx, [G3.SEEDS["tail"]])
    hw, _ = G3.core_halfwidth(ck)
    cf = G3.make_chunk("Z", F, idx, [G3.SEEDS["tail"]], fullsim=True)
    mk, nk = median_excess(ck, hw)
    mf, nf = median_excess(cf, hw)
    t_meas = mf / mk - 1.0
    # bootstrap error of the ratio, muons resampled within each sample
    out = {"half_width": hw.tolist(), "median_excess_kernel": mk.tolist(), "median_excess_fullsim": mf.tolist(),
           "n_tail_kernel": nk, "n_tail_fullsim": nf, "t_measured": t_meas.tolist(), "refits": []}
    R.log(json.dumps(out))
    refs2 = R.ref_models("ref2", P)
    names = [n + "_g0" for n in ("a", "kappa", "c", "s", "d", "eps")] + [n + "_g1" for n in ("a", "kappa", "c", "s", "d", "eps")]

    def refit(t, label):
        with np.errstate(divide="ignore", invalid="ignore"):
            c = G3.centre(None, lambda th: G3.stat_vec(refs2, th, used), cfg["J"], cfg["C"], cfg["prior"], err,
                          form_stats=G3.stat_vec(refs2, np.zeros(12), used, form_c(t, hw)))
        sh = np.asarray(c["theta_hat"]) / err
        k = int(np.argmax(np.abs(sh)))
        rec = {"label": label, "t": np.broadcast_to(np.asarray(t, dtype=float), (2,)).tolist(), "chi2_increment": float(c["chi2_exact"]),
               "shift": sh.tolist(), "largest": [names[k], float(sh[k])], "n_fits": int(c["n_fits"]), "converged": bool(c["converged"])}
        out["refits"].append(rec)
        R.log(json.dumps(rec))
        json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
        return abs(float(sh[k]))

    refit(t_meas, "t_measured")
    # t_2: bracket on a fixed ladder, then bisect in log t (at most 5 further refits)
    ladder, prev = [0.3, 1.0, 2.0, 5.0, 12.0, 30.0], None
    lo = hi = None
    for t in ladder:
        v = refit(t, "ladder")
        if v >= 2.0:
            lo, hi = prev, (t, v)
            break
        prev = (t, v)
    if hi is None:
        out["t_2"] = None
        out["t_2_note"] = "largest shift stays below 2 errors up to t = 30"
    else:
        a, b = (lo[0] if lo else 0.0), hi[0]
        for _ in range(5):
            mid = float(np.sqrt(a * b)) if a > 0 else 0.5 * b
            v = refit(mid, "bisect")
            if abs(v - 2.0) <= 0.05:
                a = b = mid
                break
            if v >= 2.0:
                b = mid
            else:
                a = mid
        out["t_2"] = float(np.sqrt(a * b)) if a > 0 else b
        out["t_2_over_t_measured"] = (np.asarray(out["t_2"]) / np.abs(t_meas)).tolist()
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    R.log("written", OUT)


if __name__ == "__main__":
    main()
