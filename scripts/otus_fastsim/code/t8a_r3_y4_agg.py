# -*- coding: utf-8 -*-
"""Y4.4: aggregate the identity-ladder outputs into verify/T8a-r3/Y4_ladder.json.

Reads (when present)
--------------------
verify/T8a-r3/Y4_ladder_{jpsi,psi2s,ups}_nominal.json   onia ladders (driver
    code/t8a_r3_ladder_onia.py)
verify/T8a-r3/Y4_ladder_z.json                          Z ladder (Y4.3,
    driver code/t8a_r3_ladder_z.py)
verify/T8a-r3/L7_world_size.json, L8_fsroff_world.json   L7/L8 panels
work/truth/embed_v1/<state>/<label>__nominal.npz          per-cell <1/pbarT>

Writes
------
verify/T8a-r3/Y4_ladder.json

The script never re-fits anything: every number is a difference of numbers
already stored by the drivers.  Increment significances use the paired
event-bootstrap standard deviations stored by the onia driver
(bootstrap[step].delta_*_sd_pct) and the profile errors stored by the Z
driver (fit_0p02.mu_err / sigma_err, propagated in quadrature).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VDIR = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3")

ONIA = ("jpsi", "psi2s", "ups")
ONIA_ORDER = ("O", "S0", "S1", "S2", "S3a", "S3b", "S4", "S5", "S6")
ONIA_TRUTH_DIR = {"jpsi": "jpsi", "psi2s": "psi2s", "ups": "ups1s"}
THRESH_PP = 0.3          # task book Y4.4: |increment| > 0.3 pp ...
NSIG = 3.0               # ... and > 3 x error


def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def pbar_inv_per_cell(region):
    """<1/pbarT> per cell label from the V6 embed-truth pairs."""
    root = os.path.join(r"D:\otus_program_data\otus_fastsim\truth", "embed_v1", ONIA_TRUTH_DIR[region])
    out = {}
    if not os.path.isdir(root):
        return out
    for fn in sorted(os.listdir(root)):
        if not fn.endswith("__nominal.npz"):
            continue
        label = fn[: -len("__nominal.npz")]
        d = np.load(os.path.join(root, fn))
        w = d["weight"].astype(np.float64)
        keep = w > 0
        if not np.any(keep):
            continue
        pbar = 0.5 * (d["pt1"][keep].astype(np.float64)
                      + d["pt2"][keep].astype(np.float64))
        good = pbar > 0
        out[label] = {"mean_inv_pbar": float(np.mean(1.0 / pbar[good])),
                      "n_pairs": int(np.count_nonzero(good))}
    return out


def ols_slope(x, y):
    """Unweighted OLS y = a + b x; returns b, se(b), t, dof."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3:
        return None
    xm, ym = x.mean(), y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    if sxx <= 0:
        return None
    b = float(np.sum((x - xm) * (y - ym)) / sxx)
    a = float(ym - b * xm)
    resid = y - (a + b * x)
    dof = n - 2
    s2 = float(np.sum(resid ** 2) / dof) if dof > 0 else float("nan")
    se = float(np.sqrt(s2 / sxx)) if s2 == s2 else float("nan")
    t = b / se if se and se > 0 else float("nan")
    return {"slope_pct_per_inv_gev": b, "slope_se": se, "intercept_pct": a,
            "t": t, "dof": int(dof), "n_cells": int(n),
            "slope_err_scaled": se}


def two_sided_p(t, dof):
    try:
        from scipy import stats
        return float(2.0 * stats.t.sf(abs(t), dof))
    except Exception:  # noqa: BLE001
        return None


def onia_table(doc):
    """Step table with cumulative bias, increments and significances."""
    steps = doc["steps"]
    boot = doc.get("bootstrap") or {}
    order = [k for k in ONIA_ORDER if k in steps]
    rows = []
    prev = None
    for name in order:
        s = steps[name]
        row = {"step": name, "n_entries": s.get("n_entries"),
               "mu_MeV": s.get("mu_MeV"), "sigma_MeV": s.get("sigma_MeV"),
               "rel_mu_pct": s.get("rel_mu_pct"),
               "rel_sigma_pct": s.get("rel_sigma_pct"),
               "chi2_ndf": s.get("chi2_ndf"),
               "converged": s.get("converged"),
               "at_bound": s.get("at_bound")}
        if name == "O":
            row.update({"delta_mu_pct": None, "delta_sigma_pct": None,
                        "err_mu_pct": None, "err_sigma_pct": None,
                        "significant_mu": False, "significant_sigma": False})
        else:
            b = boot.get(name) or {}
            dmu = (s["rel_mu_pct"] - steps[prev]["rel_mu_pct"])
            dsg = (s["rel_sigma_pct"] - steps[prev]["rel_sigma_pct"])
            emu = b.get("delta_mu_sd_pct")
            esg = b.get("delta_sigma_sd_pct")
            smu = (abs(dmu) > THRESH_PP and emu is not None
                   and abs(dmu) > NSIG * emu)
            ssg = (abs(dsg) > THRESH_PP and esg is not None
                   and abs(dsg) > NSIG * esg)
            row.update({"delta_mu_pct": dmu, "delta_sigma_pct": dsg,
                        "err_mu_pct": emu, "err_sigma_pct": esg,
                        "significant_mu": bool(smu),
                        "significant_sigma": bool(ssg),
                        "previous": prev})
        rows.append(row)
        prev = name
    return {"band": "onia", "order": order, "rows": rows}


def z_table(doc):
    steps = doc.get("steps") or {}
    order = [k for k in doc.get("step_order", []) if k in steps]
    ok_steps = [k for k in order if "fit_0p02" in steps[k]]
    if "O" not in ok_steps:
        return {"band": "z", "order": order, "rows": [],
                "note": "O step not available"}
    mu_o = steps["O"]["fit_0p02"]["mu"]
    sg_o = steps["O"]["fit_0p02"]["sigma"]
    rows = []
    prev = "O"
    for name in order:
        s = steps[name]
        if "fit_0p02" not in s:
            rows.append({"step": name, "failed": True,
                         "error": str(s.get("error"))[:300],
                         "failed_at": s.get("failed_at")})
            continue
        f = s["fit_0p02"]
        row = {"step": name, "n_entries": (s.get("run") or {}).get("n_entries"),
               "mu_MeV": 1e3 * f["mu"], "sigma_MeV": 1e3 * f["sigma"],
               "mu_err_MeV": 1e3 * (f.get("mu_err") if f.get("mu_err") is not None else np.nan),
               "sigma_err_MeV": 1e3 * (f.get("sigma_err") if f.get("sigma_err") is not None else np.nan),
               "rel_mu_pct": 100.0 * (f["mu"] - mu_o) / mu_o,
               "rel_sigma_pct": 100.0 * (f["sigma"] - sg_o) / sg_o,
               "chi2_ndf": f.get("chi2_ndf"), "converged": f.get("converged"),
               "at_bound": f.get("at_bound")}
        if name == "O":
            row.update({"delta_mu_pct": None, "delta_sigma_pct": None,
                        "err_mu_pct": None, "err_sigma_pct": None,
                        "significant_mu": False, "significant_sigma": False})
        else:
            base = steps.get(prev)
            if base is None or "fit_0p02" not in base:
                base = steps["O"]
            fb = base["fit_0p02"]
            dmu = 100.0 * (f["mu"] - fb["mu"]) / fb["mu"]
            dsg = 100.0 * (f["sigma"] - fb["sigma"]) / fb["sigma"]
            emu = 100.0 * np.hypot(f.get("mu_err") or np.nan,
                                   fb.get("mu_err") or np.nan) / abs(fb["mu"])
            esg = 100.0 * np.hypot(f.get("sigma_err") or np.nan,
                                   fb.get("sigma_err") or np.nan) / abs(fb["sigma"])
            row.update({"delta_mu_pct": dmu, "delta_sigma_pct": dsg,
                        "err_mu_pct": float(emu), "err_sigma_pct": float(esg),
                        "significant_mu": bool(abs(dmu) > THRESH_PP
                                               and abs(dmu) > NSIG * emu),
                        "significant_sigma": bool(abs(dsg) > THRESH_PP
                                                  and abs(dsg) > NSIG * esg),
                        "previous": prev})
        rows.append(row)
        prev = name
    return {"band": "z", "order": order, "rows": rows}


def pt_dependence(region, doc, thresholds=(THRESH_PP, NSIG)):
    """Per-cell cumulative bias vs <1/pbarT>, one fit per step."""
    truth = pbar_inv_per_cell(region)
    per_cell = doc.get("per_cell") or {}
    cells = sorted(truth)
    out = {"region": region, "cells": cells,
           "mean_inv_pbar": {c: truth[c]["mean_inv_pbar"] for c in cells},
           "n_pairs": {c: truth[c]["n_pairs"] for c in cells},
           "steps": {}}
    if not cells or "O" not in per_cell:
        return out
    o = per_cell["O"]
    for name, table in per_cell.items():
        if name == "O":
            continue
        xs, ys_mu, ys_sg = [], [], []
        for c in cells:
            if c not in table or c not in o:
                continue
            if not (table[c].get("converged") and o[c].get("converged")):
                continue
            xs.append(truth[c]["mean_inv_pbar"])
            ys_mu.append(100.0 * (table[c]["mu"] - o[c]["mu"]) / o[c]["mu"])
            ys_sg.append(100.0 * (table[c]["sigma"] - o[c]["sigma"]) / o[c]["sigma"])
        r_mu = ols_slope(xs, ys_mu)
        r_sg = ols_slope(xs, ys_sg)
        if r_mu is not None:
            r_mu["p"] = two_sided_p(r_mu["t"], r_mu["dof"])
            r_mu["per_cell_rel_mu_pct"] = dict(zip(
                [c for c in cells], ys_mu))
        if r_sg is not None:
            r_sg["p"] = two_sided_p(r_sg["t"], r_sg["dof"])
            r_sg["per_cell_rel_sigma_pct"] = dict(zip(
                [c for c in cells], ys_sg))
        out["steps"][name] = {"mu": r_mu, "sigma": r_sg}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(VDIR, "Y4_ladder.json"))
    args = ap.parse_args(argv)

    out = {"task": "T8a-r3", "step": "Y4.4",
           "generated_at_local": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
           "inputs": {}, "identity": {}, "onia": {}, "z": None,
           "pt_dependence": {}, "L7": None, "L8": None,
           "criteria": {"increment_pp": THRESH_PP, "n_sigma": NSIG,
                        "note": "significant = |increment| > 0.3 pp and > 3 x error "
                                "(task book Y4.4); increments are differences of "
                                "cumulative relative biases between consecutive steps"},
           "status": {}, "notes": []}

    for region in ONIA:
        path = os.path.join(VDIR, "Y4_ladder_%s_nominal.json" % region)
        out["inputs"][region] = {"path": path, "exists": os.path.exists(path),
                                 "sha256": sha256(path)}
        doc = load_json(path)
        if doc is None:
            out["status"][region] = "missing"
            continue
        out["status"][region] = "complete"
        out["onia"][region] = {
            "region": doc.get("region"),
            "args": doc.get("args"),
            "identity": doc.get("identity"),
            "identity_pass": bool(
                (doc.get("identity") or {}).get("S0_vs_O_max_abs_bin_diff") == 0.0
                and (doc.get("identity") or {}).get("S0_vs_O_n_bins_differing") == 0),
            "window": doc.get("window"),
            "table": onia_table(doc),
            "bootstrap": doc.get("bootstrap"),
            "truth_n_pairs": (doc.get("truth") or {}).get("n_pairs"),
            "s6": doc.get("s6"),
            "wall_s": doc.get("wall_s"),
        }
        out["pt_dependence"][region] = pt_dependence(region, doc)

    zpath = os.path.join(VDIR, "Y4_ladder_z.json")
    out["inputs"]["z"] = {"path": zpath, "exists": os.path.exists(zpath),
                          "sha256": sha256(zpath)}
    zdoc = load_json(zpath)
    if zdoc is None:
        out["status"]["z"] = "missing"
    else:
        ident = zdoc.get("identity") or {}
        rb = ident.get("rebuild") or {}
        out["status"]["z"] = zdoc.get("status")
        out["z"] = {
            "status": zdoc.get("status"),
            "selection": zdoc.get("selection"),
            "identity": ident,
            "identity_pass": bool(rb.get("pass_rel_p") and rb.get("pass_mass_diff")),
            "table": z_table(zdoc),
            "s_scan": zdoc.get("s_scan"),
            "old_kernel_variant": zdoc.get("old_kernel_variant"),
            "bootstrap": zdoc.get("bootstrap"),
            "wall_s": zdoc.get("wall_s"),
        }

    for tag in ("L7_world_size", "L8_fsroff_world"):
        path = os.path.join(VDIR, tag + ".json")
        doc = load_json(path)
        out["inputs"][tag] = {"path": path, "exists": doc is not None,
                              "sha256": sha256(path)}
        key = "L7" if tag.startswith("L7") else "L8"
        out[key] = doc

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, allow_nan=True)
    print("wrote", args.out)
    for region, st in out["status"].items():
        print("%-6s %s" % (region, st))
    for region, block in out["onia"].items():
        t = block["table"]
        print("--", region, "identity_pass", block["identity_pass"])
        for r in t["rows"]:
            if r["step"] == "O":
                continue
            print("   %-4s rel_mu=%+8.4f d=%+8.4f+-%s rel_sigma=%+8.4f d=%+8.4f+-%s sig=%s/%s"
                  % (r["step"], r["rel_mu_pct"], r["delta_mu_pct"],
                     ("%.4f" % r["err_mu_pct"]) if r["err_mu_pct"] is not None else "na",
                     r["rel_sigma_pct"], r["delta_sigma_pct"],
                     ("%.4f" % r["err_sigma_pct"]) if r["err_sigma_pct"] is not None else "na",
                     r["significant_mu"], r["significant_sigma"]))
    if out["z"] is not None:
        print("-- z status", out["z"]["status"], "identity_pass", out["z"]["identity_pass"])
        for r in out["z"]["table"]["rows"]:
            if r.get("failed"):
                print("   %-14s FAILED %s" % (r["step"], r["error"][:80]))
            elif r["step"] != "O":
                print("   %-14s rel_mu=%+8.4f rel_sigma=%+8.4f sig=%s/%s"
                      % (r["step"], r["rel_mu_pct"], r["rel_sigma_pct"],
                         r["significant_mu"], r["significant_sigma"]))


if __name__ == "__main__":
    main()
