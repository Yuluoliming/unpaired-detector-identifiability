"""Statistical power of each anchor, and what it does to the closure criterion.

Two different numbers get confused in this project and must be separated:

    the anchor's OWN statistical error   (from the fit: sigma_err/sigma)
    the model's closure error            (scatter of sigma_sim/sigma_meas)

If the first is comparable to the second, a fixed 10% acceptance band is not a
test of the model -- it is partly a test of the data volume. This script measures
both and re-evaluates the closure under a compatibility criterion,

    |log(sigma_sim / sigma_meas)| <= max(tolerance, k * rel_err_meas)

with k = 2, which asks "are the simulation and the anchor consistent given the
anchor's own uncertainty" instead of "is the ratio inside a fixed box".

Run:  python code/ml/closure_with_statistics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

SUM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
HV = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "hist_validation.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "closure_with_statistics.json"
TOL = 0.10          # the fixed band used in the paper
K = 2.0             # sigma compatibility factor


from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402


def key(abseta, apt):
    """(ieta, ipt) of a slice, using the anchor's own edges."""
    ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5*(abseta[0]+abseta[1]), side="right")-1,
                     0, len(ETA_EDGES)-2))
    ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5*(apt[0]+apt[1]), side="right")-1,
                     0, len(PT_EDGES)-2))
    return (ie, ip)


def main() -> int:
    summ = json.loads(SUM.read_text(encoding="utf-8"))
    hv = json.loads(HV.read_text(encoding="utf-8"))

    # anchor statistical error per (eta, pt) centre
    anchor = {}
    for reg, d in summ["regions"].items():
        for s in d["slices"]:
            f = s.get("fit")
            if not s.get("usable") or not f or not f.get("sigma_err"):
                continue
            anchor.setdefault(reg, {})[key(s["abseta"], s["apt"])] = {
                "rel_err": f["sigma_err"] / f["sigma"],
                "sigma": f["sigma"], "mu": f["mu"],
                "n_window": s["n_window"],
                "peak_yield": f.get("yield_events")}

    rep = {"tolerance": TOL, "k_sigma": K, "regions": {}}
    print(f"{'region':7s} {'bins':>5s} {'fixed 10%':>10s} {'2-sigma':>9s} "
          f"{'median stat':>12s} {'median model':>13s} {'stat/model':>11s}")
    tot_fixed = tot_sigma = tot_bins = 0
    for reg, d in hv.get("regions", {}).items():
        rows = d.get("rows", [])
        a = anchor.get(reg, {})
        nf = ns = n = 0
        stat, model = [], []
        detail = []
        for r in rows:
            k = (r["ieta"], r["ipt"]) if "ieta" in r else key(r["abseta"], r["apt"])
            if k not in a:
                continue
            ratio = r["sigma_sim_MeV"] / r["sigma_data_MeV"]
            lr = np.log(ratio)
            re = a[k]["rel_err"]
            n += 1
            ok_fixed = abs(lr) <= TOL
            ok_sig = abs(lr) <= max(TOL, K * re)
            nf += ok_fixed
            ns += ok_sig
            stat.append(re)
            model.append(abs(lr))
            detail.append({"abseta": r["abseta"], "apt": r["apt"], "ratio": float(ratio),
                           "rel_err_meas": float(re), "pass_fixed": bool(ok_fixed),
                           "pass_2sigma": bool(ok_sig),
                           "rescued": bool(ok_sig and not ok_fixed)})
        if n == 0:
            continue
        ms = float(np.median(stat)); mm = float(np.median(model))
        rep["regions"][reg] = {"n_bins": int(n), "pass_fixed": int(nf), "pass_2sigma": int(ns),
                               "median_rel_err_meas": ms, "median_abs_log_ratio": mm,
                               "stat_over_model": ms / max(mm, 1e-9),
                               "detail": detail}
        tot_fixed += nf; tot_sigma += ns; tot_bins += n
        print(f"{reg:7s} {n:5d} {nf:4d}/{n:<4d} {ns:4d}/{n:<4d} "
              f"{ms*100:11.3f}% {mm*100:12.3f}% {ms/max(mm,1e-9):10.2f}")

    rep["total"] = {"n_bins": tot_bins, "pass_fixed": tot_fixed,
                    "pass_2sigma": tot_sigma,
                    "rescued": tot_sigma - tot_fixed}
    print(f"\n  total: fixed 10% -> {tot_fixed}/{tot_bins}   "
          f"2-sigma compatibility -> {tot_sigma}/{tot_bins}   "
          f"({tot_sigma-tot_fixed} slices rescued)")
    if tot_bins:
        print(f"  out-of-sample only (excluding jpsi):")
        oos_f = sum(v["pass_fixed"] for k, v in rep["regions"].items() if k != "jpsi")
        oos_s = sum(v["pass_2sigma"] for k, v in rep["regions"].items() if k != "jpsi")
        oos_n = sum(v["n_bins"] for k, v in rep["regions"].items() if k != "jpsi")
        rep["out_of_sample"] = {"n_bins": oos_n, "pass_fixed": oos_f, "pass_2sigma": oos_s}
        print(f"    fixed 10% -> {oos_f}/{oos_n}   2-sigma -> {oos_s}/{oos_n}")
    OUT.write_text(json.dumps(rep, indent=1, default=lambda o: o.item()
                               if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
