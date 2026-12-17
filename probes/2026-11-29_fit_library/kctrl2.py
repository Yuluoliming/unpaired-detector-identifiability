"""Is the control-row excess of the J/psi fit real, or is it the plug-in denominator?

The control rows of kfit compare OS counts (dc) with  fc*N_c + (k0 + k1 x) * sc,
where sc is the realized same-sign count in the bin.  395.0/320 = 1.234 on J/psi.
Two candidate causes:
  (a) the linear-in-x shape is inadequate -> the excess is spread over bins;
  (b) the plug-in denominator  dc + kv^2 * sc  is a downward-biased stand-in for
      mu_OS + k^2 mu_SS when sc is small, so single unlucky bins make large pulls.
      Cell 17 has k0 = 10.55 over 961 template counts (24 per bin).
Tests, none of them a refit of the global likelihood:
  1. per cell: control chi2 with the global k0,k1; split by sc < 10 vs >= 10;
  2. per cell: refit (k0,k1) by weighted least squares on the raw template,
     then on a 3-bin running mean of the template (smoothed), and compare chi2;
  3. null toys on the smoothed template: draw sc ~ Poisson(smooth), dc ~ Poisson
     (model), refit (k0,k1), and record the mean chi2 of the plug-in statistic.
     If the plug-in chi2 averages 1.23 under the null, (b) explains the excess.
Writes kctrl2.json.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, "../2026-11-29_background_layer")
sys.path.insert(0, "../../task_book/G3_payload")
sys.path.insert(0, "../../src")
import kfit as K

K.MEAN_FLOOR = dict(K.MEAN_FLOOR_MEASURED)
RES = ("J", "Z")
TOYS = int(os.environ.get("KC2_TOYS", "200"))
SEED = 20261208


def smooth3(sc, xc):
    """3-bin running mean of the control bins, inside each side of the window separately.

    The bins must be grouped by x, not by array index: the two sides of the window are
    adjacent in the array but 1 GeV apart, and averaging across the gap was the first
    version's bug (it put the Z's control chi2 at 16 per row).
    """
    out = sc.copy()
    order = np.argsort(xc)
    dx = np.diff(xc[order])
    med = float(np.median(dx))
    runs, cur = [], [int(order[0])]
    for i, a in zip(range(1, order.size), order[:-1]):
        b = int(order[i])
        if abs(xc[b] - xc[cur[-1]]) <= 3.0 * med:
            cur.append(b)
        else:
            runs.append(cur); cur = [b]
    runs.append(cur)
    runs = [np.array(sorted(r)) for r in runs]
    for r in runs:
        v = sc[r]
        s = v.copy()
        if v.size >= 3:
            s[1:-1] = (v[:-2] + v[1:-1] + v[2:]) / 3.0
            s[0] = (v[0] + v[1]) / 2.0
            s[-1] = (v[-2] + v[-1]) / 2.0
        out[r] = s
    return out


def wls(dc, fc, sc, xc, N_c):
    """weighted least squares for (k0,k1) with the plug-in variance, a few sweeps."""
    kv = np.full_like(sc, sc.sum() and (dc.sum() - fc.sum() * N_c) / sc.sum())
    for _ in range(4):
        w = 1.0 / np.maximum(dc + np.maximum(kv * sc, 0.0) ** 2 / np.maximum(sc, 1e-12), 1.0)
        A = np.stack([sc, xc * sc], axis=1)
        y = dc - fc * N_c
        sw = np.sqrt(w)
        k = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        kv = k[0] + k[1] * xc
    return k


def chi2_of(dc, fc, sc, xc, N_c, k):
    kv = k[0] + k[1] * xc
    pred = fc * N_c + kv * sc
    sd = np.sqrt(np.maximum(dc, 1.0) + np.maximum(kv, 0.0) ** 2 * sc)
    r = (dc - pred) / sd
    return float(np.sum(r * r)), r


def main():
    blob = {r: json.load(open("data_fit_floor_J_v5.json" if r == "J" else "data_fit_floor_Z.json")) for r in RES}
    recs = K.layer_arrays()
    out = {"toys": TOYS, "seed": SEED, "res": {}}
    rng = np.random.default_rng(SEED)
    for res in RES:
        par = np.array(blob[res]["par"])
        base, der, S = K.model(res)
        theta, Lr, per = K.unpack(par, res)
        cells = K.CELLS[res]
        rows = []
        for k, c in enumerate(cells):
            rec = recs[res][k]
            N_m, N_c, k0, k1 = per[c]
            dc, sc, fc, xc = rec["dc"], rec["sc"], rec["fc"], rec["xc"]
            chi_glob, pull = chi2_of(dc, fc, sc, xc, N_c, (k0, k1))
            small = sc < 10
            part = {}
            for lab, m in (("sc_lt10", small), ("sc_ge10", ~small)):
                if m.any():
                    part[lab] = float(np.sum(pull[m] ** 2))
                    part[lab + "_n"] = int(m.sum())
            # 1. refit on raw template
            k_raw = wls(dc, fc, sc, xc, N_c)
            chi_raw, _ = chi2_of(dc, fc, sc, xc, N_c, k_raw)
            # 2. smoothed template
            sm = smooth3(sc, xc)
            k_sm = wls(dc, fc, sm, xc, N_c)
            chi_sm, pull_sm = chi2_of(dc, fc, sm, xc, N_c, k_sm)
            # 3. null toys on the smoothed template
            kv = k_sm[0] + k_sm[1] * xc
            mu = fc * N_c + np.maximum(kv, 0.0) * sm
            chis = np.empty(TOYS)
            for t in range(TOYS):
                d = rng.poisson(np.maximum(mu, 0.0)).astype(float)
                s = rng.poisson(np.maximum(sm, 0.0)).astype(float)
                kk = wls(d, fc, s, xc, N_c)
                chis[t] = chi2_of(d, fc, s, xc, N_c, kk)[0]
            rows.append(dict(cell=int(c), n=sc.size, k0=float(k0), k1=float(k1),
                             chi2_global=chi_glob, chi2_per_row=chi_glob / sc.size,
                             **part, k_raw=[float(v) for v in k_raw], chi2_raw=chi_raw,
                             k_sm=[float(v) for v in k_sm], chi2_smooth=chi_sm,
                             chi2_smooth_per_row=chi_sm / sc.size,
                             toy_mean_chi2=float(np.mean(chis)),
                             toy_mean_per_row=float(np.mean(chis) / sc.size),
                             toy_p95_per_row=float(np.percentile(chis, 95) / sc.size),
                             sc_sum=float(sc.sum()), k0_sc_sum=float(k0 * sc.sum()),
                             dc_sum=float(dc.sum())))
            print("%s cell %-2d  n %2d  k0 %5.2f  chi2 %6.1f (%4.2f/row)  raw %6.1f  smooth %6.1f (%4.2f)  toy %5.2f (%4.2f/row, p95 %4.2f)  sc<10: %d bins chi2 %5.1f"
                  % (res, c, sc.size, k0, chi_glob, chi_glob / sc.size, chi_raw, chi_sm, chi_sm / sc.size,
                     np.mean(chis), np.mean(chis) / sc.size, np.percentile(chis, 95) / sc.size,
                     part.get("sc_lt10_n", 0), part.get("sc_lt10", 0.0)))
        out["res"][res] = rows
        n = sum(r["n"] for r in rows)
        print("--- %s total rows %d  chi2(global k) %6.1f (%4.3f/row)  raw %6.1f  smooth %6.1f (%4.3f/row)  toy mean %5.3f/row"
              % (res, n, sum(r["chi2_global"] for r in rows), sum(r["chi2_global"] for r in rows) / n,
                 sum(r["chi2_raw"] for r in rows), sum(r["chi2_smooth"] for r in rows),
                 sum(r["chi2_smooth"] for r in rows) / n, sum(r["toy_mean_chi2"] for r in rows) / n))
    json.dump(out, open("kctrl2.json", "w"), indent=1)
    print("wrote kctrl2.json")


if __name__ == "__main__":
    main()
