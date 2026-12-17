# -*- coding: utf-8 -*-
"""The twelve derivatives with the fifth-version weights, compiled on the JPG2 pool itself.

krefit_jpg2.py swapped the fit's model pool to JPG2 but reused the derivative table compiled on the cached npz
(ktheta_v5_J.json), and wrote that shortcut into its docstring.  This script closes it: it repeats kv5theta.py's
pass on the JPG2 pool, which kpool_dump.py has written with the fifth-version weights on every second kept row.

The row subset matters only for noise, because the derivatives are ratios of moment changes; it is why the file is
half of the pool.  The theta = 0 moments reported here are the subset's; the fit takes theta = 0 from the full pool
(kpool_v5.json cells[c].jpg2_all) and only the d table from this file, which make_fit_input.py assembles into
ktheta_v5_J_jpg2full.json.

Predictions, written before the run:
  A1  the subset's stride-1 moments equal the full JPG2 pool's (kpool_v5.json jpg2_all) to 0.03 MeV on the mean and
      0.3 percent on the variance (measured in kpool_dump.py; this script re-reports it);
  A2  the affine model at the test point reproduces a direct build: mean < 1e-4 GeV, var < 1e-3 GeV^2, fw < 1e-4,
      charge < 1e-4 (the cached-pool run gave 2.4e-5, 2.4e-6, 1.5e-4, 1.7e-5);
  A3  the derivative from the step and from half the step agree within 20 percent (medians 0.95 to 1.05);
  A4  the twelve sensitivities differ from the cached pool's by a median of at most 3 percent on the window mean and
      5 percent on the variance, the two pools holding nearly the same generator rows.

usage: python -B kv5theta_jpg2.py   (GPU).  Writes ktheta_v5_J_jpg2_d.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_spectrum_from_data"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kbackend as KB  # noqa: E402
import ktheta as KT  # noqa: E402
import kv5 as KV  # noqa: E402

STEP_FRACTION = float(os.environ.get("KT_STEP", "0.01"))
STRIDE_DER = int(os.environ.get("K5_STRIDE", "4"))
FIRST_ROW = int(os.environ.get("K5_FIRST", "0"))          # 0 or 1: which half of the dump the pass reads
OUT_JSON = os.environ.get("K5_OUT", "ktheta_v5_J_jpg2_d.json")
POOL_NPZ = os.path.join(os.path.dirname(KV.CACHE), "jpg2_pool_250_half.npz")
KEYS = ("q", "pt", "gpt", "eta", "phi")


def load_pool():
    z = np.load(POOL_NPZ)
    j = {"n": int(z["n"][0])}
    for k in KEYS:
        j[k] = z[k]
    w = z["w"].astype(np.float64)
    print("pool %d rows, w5>0 %d, sum w %.1f" % (j["n"], int((w > 0).sum()), float(w.sum())), flush=True)
    return j, w


def main():
    priors = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
    j, w = load_pool()
    out = {"res": "J", "pool": "jpg2_pool_250_half", "step_fraction": STEP_FRACTION,
           "stride_der": STRIDE_DER, "priors": priors.tolist()}

    base1, meta1 = KB.model_cell_sums("J", None, j, None, None, 1, 1, w_override=w)
    mom1 = KB.moments(base1, "J")
    out["theta0"] = {str(c): {k: float(v) for k, v in d.items()} for c, d in mom1.items()}
    ref = json.load(open(os.path.join(HERE, "kpool_v5.json"), encoding="utf-8"))
    a1 = {}
    for c, d in mom1.items():
        r = ref["cells"].get(str(c), {}).get("jpg2_all")
        if r is None:
            continue
        a1[str(c)] = {"dmean_MeV": 1e3 * (d["mean"] - r["mean"]), "dvar_percent": 100.0 * (d["var"] / r["var"] - 1.0)}
    out["A1_vs_full_pool"] = a1
    print("A1 vs full pool: max |dmean| %.3f MeV, max |dvar| %.3f percent"
          % (max(abs(v["dmean_MeV"]) for v in a1.values()), max(abs(v["dvar_percent"]) for v in a1.values())),
          flush=True)

    idx = np.arange(FIRST_ROW, j["n"], STRIDE_DER)
    base_sums, meta = KB.model_cell_sums("J", None, j, None, None, 1, STRIDE_DER, idx=idx, w_override=w)
    base = KT.moments_of(base_sums)
    out["base"] = {str(c): {k: float(v) for k, v in d.items()} for c, d in base.items()}
    out["meta"] = meta
    print("stride-%d base done" % STRIDE_DER, flush=True)

    der, hstep = {}, {}
    for k in range(12):
        h = STEP_FRACTION * priors[k]
        hstep[k] = h
        sp, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, +h), 1, STRIDE_DER, idx=idx, w_override=w)
        sm, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, -h), 1, STRIDE_DER, idx=idx, w_override=w)
        der[k] = KT.diff(KT.moments_of(sm), KT.moments_of(sp), h)
        print("param %2d done" % k, flush=True)
    der_half = {}
    for k in range(12):
        h2 = 0.5 * hstep[k]
        sp, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, +h2), 1, STRIDE_DER, idx=idx, w_override=w)
        sm, _ = KB.model_cell_sums("J", None, j, None, KT.theta_vec(k, -h2), 1, STRIDE_DER, idx=idx, w_override=w)
        der_half[k] = KT.diff(KT.moments_of(sm), KT.moments_of(sp), h2)
    l3 = {}
    for k in range(12):
        ratios = []
        for c in base:
            for key in ("mean", "var"):
                a_, b_ = der[k][c][key], der_half[k][c][key]
                big = max(abs(a_), abs(b_))
                if big > 0 and (key == "mean" and big > 1e-6 or key == "var" and big > 1e-5):
                    ratios.append(b_ / a_)
        l3[str(k)] = float(np.median(ratios)) if ratios else float("nan")

    t_test = 0.1 * priors * np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1.0])
    direct, _ = KB.model_cell_sums("J", None, j, None, t_test, 1, STRIDE_DER, idx=idx, w_override=w)
    dm = KT.moments_of(direct)
    l2 = {"mean": 0.0, "var": 0.0, "fw": 0.0, "charge": 0.0}
    for c in base:
        for key in ("fw", "mean", "var", "charge"):
            pred = base[c][key] + sum(der[k][c][key] * t_test[k] for k in range(12))
            l2[key] = max(l2[key], abs(pred - dm[c][key]))

    old = json.load(open(os.path.join(HERE, "ktheta_v5_J.json"), encoding="utf-8"))
    a4 = {}
    print("\n%-9s %12s %12s %8s" % ("param", "cached d(mean)", "jpg2 d(mean)", "ratio"))
    for k in range(12):
        rows = []
        for c in base:
            o = old["d"][str(k)].get(str(c))
            if o is None:
                continue
            for key in ("mean", "var"):
                if abs(o[key]) > (1e-6 if key == "mean" else 1e-5):
                    rows.append(der[k][c][key] / o[key])
        a4[str(k)] = {"median_ratio_mean": float(np.median([r for r in rows])) if rows else float("nan")}
        print("%-9s %12.4g %12.4g" % (KT.NAMES[k] if hasattr(KT, "NAMES") else "p%d" % k,
                                      old["d"][str(k)]["2"]["mean"], der[k][2]["mean"]), flush=True)
    out.update({"d": {str(k): {str(c): {kk: float(vv) for kk, vv in d.items()} for c, d in der[k].items()}
                      for k in der},
                "h": {str(k): hstep[k] for k in hstep},
                "test_theta": t_test.tolist(),
                "L2_abs_error": l2, "L2_direct": {str(c): {k: float(v) for k, v in d.items()} for c, d in dm.items()},
                "L3_step_ratio_median": l3, "A4_ratio_vs_cached": a4})
    print("L2 absolute error %s" % {k: "%.2e" % v for k, v in l2.items()}, flush=True)
    print("L3 step-ratio medians %s" % {k: round(v, 3) for k, v in l3.items()}, flush=True)
    out["first_row"] = FIRST_ROW
    json.dump(out, open(os.path.join(HERE, OUT_JSON), "w", encoding="utf-8"), indent=1)
    print("wrote %s" % OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
