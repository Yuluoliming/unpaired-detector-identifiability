"""Is the J/psi control-row excess the template's own noise, and does the fit care?

Part A  the same-sign template's bin-to-bin dispersion: fit each cell's control counts
        with a cubic in x by Poisson scoring and report Pearson chi2 / (n - 4).  A value
        above one says the template is over-dispersed relative to Poisson, which is what
        the control rows' denominator sqrt(dc + k^2 sc) assumes.
Part B  refit the twelve parameters with a smoothed template (3-bin running mean inside
        each side of the window, applied to sc and to sw), warm-started from the adopted
        solution; compare with the same warm start on the raw template.  The chi2 values
        are not comparable (the denominator changes with the template) -- the parameters
        are.  Run with KCTRL3_PAR=... to choose the starting solution.
Writes kctrl3.json.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, "../2026-11-29_background_layer")
sys.path.insert(0, "../../task_book/G3_payload")
sys.path.insert(0, "../../src")
import kfit as K

K.MEAN_FLOOR = dict(K.MEAN_FLOOR_MEASURED)


def run3(v, xc):
    out = v.copy()
    order = np.argsort(xc)
    dx = np.diff(xc[order])
    med = float(np.median(dx)) if dx.size else 1.0
    runs, cur = [], [int(order[0])]
    for i in range(1, order.size):
        b = int(order[i])
        if abs(xc[b] - xc[cur[-1]]) <= 3.0 * med:
            cur.append(b)
        else:
            runs.append(cur); cur = [b]
    runs.append(cur)
    for r in runs:
        r = np.array(sorted(r))
        if r.size < 3:
            continue
        s = (v[r[:-2]] + v[r[1:-1]] + v[r[2:]]) / 3.0
        out[r[1:-1]] = s
    return out


def dispersion(sc, xc):
    """Local over-dispersion index of a histogram, immune to the overall shape.

    For an interior bin, compare sc_i with the mean of its two neighbours inside the same
    side of the window:  r_i = sc_i - (sc_{i-1} + sc_{i+1})/2.  If the counts are Poisson,
    E[r_i^2] = mu_i + (mu_{i-1} + mu_{i+1})/4, and mu is estimated by the neighbours
    themselves.  The index is mean(r^2 / that).  One means Poisson; two means the bins
    scatter like a variance of twice the mean.
    """
    order = np.argsort(xc)
    dx = np.diff(xc[order])
    med = float(np.median(dx)) if dx.size else 1.0
    runs, cur = [], [int(order[0])]
    for i in range(1, order.size):
        b = int(order[i])
        if abs(xc[b] - xc[cur[-1]]) <= 3.0 * med:
            cur.append(b)
        else:
            runs.append(cur); cur = [b]
    runs.append(cur)
    num, den, n = 0.0, 0.0, 0
    for r in runs:
        r = np.array(sorted(r))
        if r.size < 5:
            continue
        v = sc[r].astype(float)
        r_i = v[1:-1] - 0.5 * (v[:-2] + v[2:])
        var = np.maximum(v[1:-1] + 0.25 * (v[:-2] + v[2:]), 1e-9)
        num += float(np.sum(r_i ** 2 / var)); den += r_i.size; n += r_i.size
    return num / max(den, 1.0), n


def damped_fit(par, res, recs, data, base, der, S, N_m0, iters=200, tol=1e-6):
    """Gauss-Newton with a backtracking line search and the whitening refreshed each step.

    kfit.fit takes the full step; on a template the starting point was not fitted to, that
    step is tens of thousands of sigma along the soft L/delta direction and the iteration
    leaves the physical region (SVD failure at iteration 3).  Here every step is halved
    until chi2 falls.
    """
    n = par.size
    chi_prev = np.inf
    it = 0
    for it in range(iters):
        C4 = K.whiteners(par, res, recs, data, base, der, S)
        r0 = K.residuals(par, res, recs, data, base, der, S, N_m0, C4)
        chi0 = float(r0 @ r0)
        J = K._jac(par, res, recs, data, base, der, S, N_m0, C4)
        if not np.all(np.isfinite(J)) or not np.all(np.isfinite(r0)):
            bad = np.unique(np.where(~np.isfinite(J))[1])
            print("   non-finite at it %d: r0 %d, J %d, cols %s, par[:4] %s"
                  % (it, int(np.sum(~np.isfinite(r0))), int(np.sum(~np.isfinite(J))),
                     bad[:12].tolist(), np.round(par[:4], 6).tolist()))
            break
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        alpha, ok = 1.0, False
        while alpha > 1e-3:
            pt = par + alpha * d
            try:
                C4t = K.whiteners(pt, res, recs, data, base, der, S)
                rt = K.residuals(pt, res, recs, data, base, der, S, N_m0, C4t)
                chi = float(rt @ rt)
            except np.linalg.LinAlgError:
                alpha *= 0.5
                continue
            if np.isfinite(chi) and chi < chi0:
                par, ok = pt, True
                break
            alpha *= 0.5
        if not ok:
            break
        cov = K.scaled_cov(J.T @ J)
        step = np.max(np.abs(alpha * d) / np.sqrt(np.maximum(np.diag(cov), 1e-300)))
        if step < tol:
            break
    theta, Lr, per = K.unpack(par, res)
    print("   solution: theta %s" % np.round(theta, 6).tolist())
    print("   solution: per cell [N_m, N_c, k0, k1] %s"
          % [[round(float(v), 3) for v in per[c]] for c in K.CELLS[res]])
    C4 = K.whiteners(par, res, recs, data, base, der, S)
    if not all(np.all(np.isfinite(M)) for M in C4):
        print("   whitening not finite at the solution; cov skipped")
        return {"par": par, "chi2": float("nan"), "ndf": int(par.size), "iters": it + 1,
                "cov": np.full((n, n), np.nan)}
    r = K.residuals(par, res, recs, data, base, der, S, N_m0, C4)
    J = K._jac(par, res, recs, data, base, der, S, N_m0, C4)
    return {"par": par, "chi2": float(r @ r), "ndf": int(r.size - n), "iters": it + 1,
            "cov": K.scaled_cov(J.T @ J)}


def main():
    srcs = {"J": os.environ.get("KCTRL3_PAR", "data_fit_floor_J_v5.json"),
            "Z": os.environ.get("KCTRL3_PAR_Z", "data_fit_floor_Z.json")}
    recs_all = K.layer_arrays()
    out = {"start": srcs, "dispersion": {}, "refit": {}}
    for res in ("J", "Z"):
        src = srcs[res]
        par0 = np.array(json.load(open(src))["par"])
        base, der, S = K.model(res)
        theta, Lr, per = K.unpack(par0, res)
        recs = recs_all[res]
        data = K.data_four(res)
        N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[res], recs)}
        disp = []
        for c, r in zip(K.CELLS[res], recs):
            idx, nb = dispersion(np.asarray(r["sc"], float), np.asarray(r["xc"], float))
            disp.append(dict(cell=int(c), index=float(idx), n_bins=int(nb),
                             sc_sum=float(r["sc"].sum()), sc_per_bin=float(r["sc"].mean())))
        out["dispersion"][res] = disp
        print("%s template dispersion (1 = Poisson) %s  |  counts per bin %s" %
              (res, " ".join("c%d %.2f" % (d["cell"], d["index"]) for d in disp),
               " ".join("%d" % d["sc_per_bin"] for d in disp)))

        def build(smooth):
            rs = []
            for r in recs:
                q = dict(r)
                if smooth:
                    q["sc"] = run3(np.asarray(r["sc"], float), np.asarray(r["xc"], float))
                    q["sw"] = run3(np.asarray(r["sw"], float), np.asarray(r["xw"], float))
                rs.append(q)
            return rs

        for tag, smooth in (("raw", False), ("smooth", True)):
            rs = build(smooth)
            dat = {c: dict(data[c]) for c in K.CELLS[res]}
            for c, r in zip(K.CELLS[res], rs):
                dat[c]["dc"] = r["dc"]
            f = damped_fit(par0 if not smooth else K.start(res, rs, dat, base, sigma=0.0),
                           res, rs, dat, base, der, S, N_m0)
            sig = np.sqrt(np.maximum(np.diag(np.asarray(f["cov"], float)), 0.0))[:12]
            th = np.asarray(f["par"])[:12]
            out["refit"].setdefault(res, {})[tag] = dict(
                chi2=float(f["chi2"]), ndf=int(f["ndf"]), iters=int(f["iters"]),
                theta=[float(v) for v in th], sigma=[float(v) for v in sig],
                dpar=[float(v) for v in (th - theta)], dsig=[float(v) for v in (th - theta) / sig])
            if tag == "raw":
                raw_th, raw_sig = th.copy(), sig.copy()
            else:
                print("   smooth - raw: dpar %s  (in raw sigma: %s)"
                      % (np.round(th - raw_th, 6).tolist(),
                         np.round((th - raw_th) / raw_sig, 3).tolist()))
            print("   %-6s chi2 %8.2f / %d  %.3f  iters %d  max |dpar|/sig %.3f  dpar %s"
                  % (tag, f["chi2"], f["ndf"], f["chi2"] / f["ndf"], f["iters"],
                     np.max(np.abs((th - theta) / sig)), np.round(th - theta, 6).tolist()))
    json.dump(out, open("kctrl3.json", "w"), indent=1)
    print("wrote kctrl3.json")


if __name__ == "__main__":
    main()
