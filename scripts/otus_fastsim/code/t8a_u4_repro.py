# -*- coding: utf-8 -*-
"""T8a U4 step 1: reproduce the legacy per-cell anchor tables on data.

Reads dimuon_anchor/work/datasets/dimuon_pairs_v1 (read-only, R1), bins pairs into
the legacy |eta| x pT cell grid (mean |eta|, mean pT of the two muons, searchsorted+clip
exactly as dimuon_anchor/code/measure_anchor.py lines 227-231), histograms the four
legacy mass regions, and fits every cell with code/t4_anchorfit.py (sha256 49C01C52...).

Outputs
  verify/T8a/U4_old_repro.json      per cell: fit, chi2/ndf, bite-boundary flags
  work/anchors/anchors_v1_repro_<res>.csv

Run with repo/.venv/Scripts/python.exe (numpy + scipy only).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))

import t4_anchorfit as A  # noqa: E402

PAIRS = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"
OUT_JSON = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U4_old_repro.json")
OUT_DIR = os.path.join(r"D:\otus_program_data\otus_fastsim\anchors")
UP_CSV = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\tables\anchors_jpsi_v1.csv"
UP_SUM = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json"

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA, N_PT = 4, 5

# legacy regions (dimuon_anchor/code/measure_anchor.py REGIONS, lines 50-61)
REGIONS = {
    "jpsi": dict(m_edges=np.arange(2.55, 3.60, 0.0005), fit=(2.60, 3.55),
                 sb=((2.60, 2.85), (3.30, 3.55)), natural=0.0, pdg=3.096900, kind="gauss"),
    "psi2s": dict(m_edges=np.arange(3.45, 4.10, 0.0010), fit=(3.50, 4.05),
                  sb=((3.50, 3.60), (3.80, 4.05)), natural=0.0, pdg=3.686097, kind="gauss"),
    "ups1s": dict(m_edges=np.arange(9.00, 9.92, 0.0010), fit=(9.10, 9.86),
                  sb=((9.10, 9.25), (9.65, 9.86)), natural=0.0, pdg=9.460300, kind="gauss"),
    "z": dict(m_edges=np.arange(72.0, 112.0, 0.02), fit=(76.0, 106.0),
              sb=((76.0, 82.0), (100.0, 106.0)), natural=2.4952, pdg=91.187600, kind="voigt"),
}


def compile_acc():
    acc = {}
    for res, spec in REGIONS.items():
        n_m = len(spec["m_edges"]) - 1
        acc[res] = {"n_m": n_m, "hist": np.zeros((N_ETA * N_PT, n_m), dtype=np.int64)}
    return acc


def pass_shards(acc):
    shards = sorted(f for f in os.listdir(PAIRS) if f.endswith(".npz"))
    t0 = time.time()
    n_rows = 0
    m_lo = min(float(s["m_edges"][0]) for s in REGIONS.values())
    m_hi = max(float(s["m_edges"][-1]) for s in REGIONS.values())
    use = [("pt1", None), ("eta1", None), ("pt2", None), ("eta2", None), ("m", None)]
    for i, name in enumerate(shards):
        with np.load(os.path.join(PAIRS, name)) as z:
            pt1 = np.asarray(z["pt1"], dtype=np.float64)
            eta1 = np.asarray(z["eta1"], dtype=np.float64)
            pt2 = np.asarray(z["pt2"], dtype=np.float64)
            eta2 = np.asarray(z["eta2"], dtype=np.float64)
            m = np.asarray(z["m"], dtype=np.float64)
        n = m.size
        n_rows += n
        abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
        apt = 0.5 * (pt1 + pt2)
        ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, N_ETA - 1)
        ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, N_PT - 1)
        cell = ie * N_PT + ip
        in_m = (m >= m_lo) & (m < m_hi)
        for res, spec in REGIONS.items():
            edges = spec["m_edges"]
            sel = in_m & (m >= edges[0]) & (m < edges[-1])
            if not np.any(sel):
                continue
            im = np.searchsorted(edges, m[sel], side="right") - 1
            nb = acc[res]["n_m"]
            flat = cell[sel] * nb + im
            acc[res]["hist"] += np.bincount(flat, minlength=N_ETA * N_PT * nb).reshape(
                N_ETA * N_PT, nb)
        print(f"shard {i+1}/{len(shards)} {name} rows={n:,} elapsed={time.time()-t0:.1f}s",
              flush=True)
    return n_rows, time.time() - t0


def chi2_ndf(counts, spec, fit):
    edges = spec["m_edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    lo, hi = spec["fit"]
    msk = (centers >= lo) & (centers <= hi)
    x = centers[msk]
    y = np.asarray(counts, dtype=np.float64)[msk]
    p = np.asarray(fit["p0"], dtype=np.float64)
    f = A.gauss_model(float(np.mean(x)), spec["kind"] if "kind" in spec else "gauss")
    model = f(x, *p)
    chi2 = float(np.sum((y - model) ** 2 / np.maximum(y, 1.0)))
    return chi2, int(y.size - p.size), chi2 / max(y.size - p.size, 1)


def cells_block(acc, n_rows, read_s):
    out = {}
    for res, spec in REGIONS.items():
        hist = acc[res]["hist"]
        nb = acc[res]["n_m"]
        rows = []
        for ie in range(N_ETA):
            for ip in range(N_PT):
                c = ie * N_PT + ip
                counts = hist[c]
                tag = f"{res}/ieta{ie}/ipt{ip}"
                r = A.fit_slice(counts, 0.5 * (spec["m_edges"][:-1] + spec["m_edges"][1:]),
                                spec, kind=spec["kind"], tag=tag, pdg=spec["pdg"])
                rec = {"ieta": ie, "ipt": ip,
                       "abseta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])],
                       "apt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])],
                       "n_window": r["n_window"],
                       "converged": bool(r["converged"]),
                       "usable": bool(r.get("usable", False))}
                if r.get("error"):
                    rec["error"] = r["error"]
                if r.get("fit"):
                    f = r["fit"]
                    rec.update({"mu": f["mu"], "mu_err": f["mu_err"],
                                "sigma": f["sigma"], "sigma_err": f["sigma_err"],
                                "gamma": f["gamma"], "gamma_err": f["p_err"][3] if spec["kind"] == "voigt" else 0.0,
                                "yield_events": f["yield_events"],
                                "tail_frac_3sig": f["tail_frac_3sig"],
                                "p0": f["p0"], "p_err": f["p_err"]})
                    chi2, ndf, chi2ndf = chi2_ndf(counts, dict(spec, kind=spec["kind"]), f)
                    rec["chi2"] = chi2
                    rec["ndf"] = ndf
                    rec["chi2_ndf"] = chi2ndf
                rec["quality"] = r.get("quality")
                rec["sideband"] = r.get("sideband")
                rows.append(rec)
        out[res] = rows
    return out


def compare_upstream(cells):
    """Per-cell comparison against the legacy tables (jpsi CSV + summary.json)."""
    import csv
    comp = {"jpsi_csv": {}, "summary": {}, "notes": []}
    path = UP_CSV
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                key = (int(row["ieta"]), int(row["ipt"]))
                comp["jpsi_csv"][f"{key[0]}-{key[1]}"] = {
                    "n_window": float(row["n_window"]),
                    "sigma_MeV": float(row["sigma_MeV"]),
                    "sigma_err_MeV": float(row["sigma_err_MeV"]),
                    "mu_MeV": float(row["mu_MeV"]),
                    "mu_minus_pdg_MeV": float(row["mu_minus_pdg_MeV"]),
                    "yield": float(row["yield"]),
                    "usable": bool(int(row["usable"])),
                }
    if os.path.exists(UP_SUM):
        s = json.load(open(UP_SUM, encoding="utf-8"))
        for res, blk in s["regions"].items():
            for sl in blk.get("slices", []):
                lo, hi = sl["abseta"]
                plo, phi_ = sl["apt"]
                ie = int(np.searchsorted(ETA_EDGES, 0.5 * (lo + hi), side="right") - 1)
                ip = int(np.searchsorted(PT_EDGES, 0.5 * (plo + phi_), side="right") - 1)
                key = f"{ie}-{ip}"
                f = sl.get("fit") or {}
                comp["summary"].setdefault(res, {})[key] = {
                    "n_window": sl["n_window"], "abseta": [lo, hi], "apt": [plo, phi_],
                    "mu": f.get("mu"), "sigma": f.get("sigma"), "gamma": f.get("gamma"),
                    "yield_events": f.get("yield_events"), "usable": sl.get("usable"),
                }
    # join differences
    diffs = {}
    j = comp["jpsi_csv"]
    for row in cells["jpsi"]:
        key = f"{row['ieta']}-{row['ipt']}"
        up = j.get(key)
        if up is None or not row.get("mu"):
            continue
        diffs[key] = {
            "d_mu_MeV": (row["mu"] - up["mu_MeV"] / 1000.0) * 1000.0,
            "d_sigma_MeV": (row["sigma"] - up["sigma_MeV"] / 1000.0) * 1000.0,
            "d_n_window": row["n_window"] - up["n_window"],
        }
    comp["jpsi_csv_vs_repro"] = diffs
    if diffs:
        comp["jpsi_csv_max_abs_d_mu_MeV"] = max(abs(v["d_mu_MeV"]) for v in diffs.values())
        comp["jpsi_csv_max_abs_d_sigma_MeV"] = max(abs(v["d_sigma_MeV"]) for v in diffs.values())
        comp["jpsi_csv_max_abs_d_n_window"] = max(abs(v["d_n_window"]) for v in diffs.values())
    return comp


def problems(cells):
    """U4 item 2: list the failure modes of the legacy model per cell."""
    res = {}
    for name, rows in cells.items():
        bad = []
        for r in rows:
            if not r.get("mu"):
                bad.append({"cell": f"{r['ieta']}-{r['ipt']}", "reason": r.get("error", "no fit"),
                            "n_window": r["n_window"]})
                continue
            tags = []
            if r.get("chi2_ndf", 0) > 5.0:
                tags.append("chi2_ndf>5")
            if abs(r["mu"] - REGIONS[name]["pdg"]) > 3.0 * r["mu_err"]:
                tags.append("mu_runaway")
            if name == "z":
                g, ge = r["gamma"], r.get("gamma_err", 0.0)
                if g <= 0.0500001:
                    tags.append("gamma_at_lower_bound")
                elif g >= 24.99:
                    tags.append("gamma_at_upper_bound")
            if not r.get("converged"):
                tags.append("not_converged")
            if tags:
                bad.append({"cell": f"{r['ieta']}-{r['ipt']}", "tags": tags,
                            "mu": r["mu"], "mu_err": r["mu_err"], "sigma": r["sigma"],
                            "gamma": r.get("gamma"), "chi2_ndf": r.get("chi2_ndf"),
                            "n_window": r["n_window"]})
        res[name] = bad
    return res


def write_csv(cells):
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, rows in cells.items():
        path = os.path.join(OUT_DIR, f"anchors_v1_repro_{name}.csv")
        cols = ["ieta", "ipt", "abseta_lo", "abseta_hi", "apt_lo", "apt_hi", "n_window",
                "converged", "usable", "mu", "mu_err", "sigma", "sigma_err", "gamma",
                "yield_events", "tail_frac_3sig", "chi2", "ndf", "chi2_ndf"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv_writer = None
            import csv as _csv
            w = _csv.writer(fh)
            w.writerow(cols)
            for r in rows:
                w.writerow([r["ieta"], r["ipt"], r["abseta"][0], r["abseta"][1],
                            r["apt"][0], r["apt"][1], r["n_window"], int(r["converged"]),
                            int(r.get("usable", False)),
                            r.get("mu", ""), r.get("mu_err", ""), r.get("sigma", ""),
                            r.get("sigma_err", ""), r.get("gamma", ""),
                            r.get("yield_events", ""), r.get("tail_frac_3sig", ""),
                            r.get("chi2", ""), r.get("ndf", ""), r.get("chi2_ndf", "")])
        print("wrote", path)


def main():
    t0 = time.time()
    acc = compile_acc()
    n_rows, read_s = pass_shards(acc)
    cells = cells_block(acc, n_rows, read_s)
    comp = compare_upstream(cells)
    prob = problems(cells)
    payload = {
        "task": "T8a U4 step 1-2: legacy anchor table reproduction + failure-mode list",
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": PAIRS,
        "n_pairs_scanned": int(n_rows),
        "read_and_hist_s": round(read_s, 1),
        "grid": {"eta_edges": ETA_EDGES.tolist(), "pt_edges": PT_EDGES.tolist(),
                 "cell_definition": "ietà=searchsorted(mean|eta|)-1, ipt=searchsorted(mean pT)-1, clipped as upstream"},
        "regions": {k: {"m_edges": [float(v["m_edges"][0]), float(v["m_edges"][-1]),
                                    float(v["m_edges"][1] - v["m_edges"][0])],
                        "fit": list(v["fit"]), "sideband": [list(s) for s in v["sb"]],
                        "kind": v["kind"], "pdg": v["pdg"]}
                    for k, v in REGIONS.items()},
        "cells": cells,
        "upstream_comparison": comp,
        "legacy_problem_list": prob,
        "fit_kernel": {"module": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_anchorfit.py",
                       "sha256": "49C01C5286EFA8EC6654DB36851670D02C1AC568514577A0E1C7AEE7ECCA5108",
                       "model": "Gaussian/Voigt + quadratic background, unweighted least squares on bin counts (legacy)"},
        "wall_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    write_csv(cells)
    print("wrote", OUT_JSON)
    print("jpsi vs upstream max|dmu| MeV:", comp.get("jpsi_csv_max_abs_d_mu_MeV"),
          " max|dsigma| MeV:", comp.get("jpsi_csv_max_abs_d_sigma_MeV"),
          " max|dn|:", comp.get("jpsi_csv_max_abs_d_n_window"))
    for k, v in prob.items():
        print("problems", k, len(v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
