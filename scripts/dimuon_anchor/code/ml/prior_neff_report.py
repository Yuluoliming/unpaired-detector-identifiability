"""Effective sample size of the generator prior, per anchor cell.

The prior is reweighted in pair pT to the data; the weight of an
event is the data/generator pT ratio.  For each resonance we report, per
generation-level cell, the raw event count, the weight sum, the effective
sample size N_eff = (sum w)^2 / sum w^2, the weight range and the fraction of
the total weight.  Settings (a) and (b) are the two reweighting choices used by
the delivered chain (grid 0-60 and 0-30 GeV, both clamping out-of-grid events
into the edge cells, no acceptance selection).  Settings (c) and (d) require the
acceptance fix that is blocked by the H1 stop condition, so they are recorded
as BLOCKED and no values are invented.

Setting (b) additionally reports the reco-level N_eff after the delivered
response smearing, using the same fixed seed and weights.

Run:  py -3.10 code/ml/prior_neff_report.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml import prior_fiducial as pf  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402
from ml.fit_anchors_v2 import HISTS, load_kinematics  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

ZP = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "prior_neff_report.json"
MD = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs") / "prior_neff.md"
REGIONS = ("jpsi", "psi2s", "ups1s")
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1


def _cell_index(abseta, apt, clip=True):
    ie = np.searchsorted(ETA_EDGES, abseta, side="right") - 1
    ip = np.searchsorted(PT_EDGES, apt, side="right") - 1
    if clip:
        ie = np.clip(ie, 0, N_ETA - 1)
        ip = np.clip(ip, 0, N_PT - 1)
    return ie, ip


def _weight(pt, ratio, grid):
    idx = np.clip(np.searchsorted(grid, pt, side="right") - 1,
                  0, grid.size - 2)
    return ratio[idx]


def _ratio_from_data(ptd, ptp, grid):
    hd, _ = np.histogram(ptd, bins=grid)
    hp, _ = np.histogram(ptp, bins=grid)
    return (hd + 1.0) / (hp + 1.0)


def _data_pt_ensemble_bias(region):
    """The pT sample used by code/ml/ensemble_bias.py (mass window +-0.15)."""
    m0 = RESONANCES[region].mass
    parts = []
    for f in sorted(DSET.glob("part-*.npz"))[:6]:
        with np.load(f) as d:
            m = d["m"]
            sel = (m > m0 - 0.15) & (m < m0 + 0.15)
            parts.append(d["pt"][sel])
        if sum(a.size for a in parts) > 800_000:
            break
    if not parts:
        raise FileNotFoundError(f"no data shards under {DSET}")
    return np.concatenate(parts)


def _data_pt_training(region):
    """The pT sample used by fit_anchors_v2.PriorReweightedTruth."""
    edges = np.load(HISTS)[f"m_edges_{region}"]
    kin = load_kinematics(float(edges[0]), float(edges[-1]))
    obs = pair_observables(kin["pt1"], kin["eta1"], kin["phi1"],
                           kin["pt2"], kin["eta2"], kin["phi2"])
    return obs["pt"]


def _cell_rows(eta1, eta2, pt1, pt2, w, cells=None):
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    if cells is None:
        ie, ip = _cell_index(abseta, apt)
    else:
        ie, ip = cells
    eta_out = (np.abs(eta1) >= 2.4) | (np.abs(eta2) >= 2.4)
    pt_low = apt < 3.5
    pt_high = apt >= 200.0
    total = float(np.sum(w))
    rows = []
    for a in range(N_ETA):
        for b in range(N_PT):
            sel = (ie == a) & (ip == b)
            n = int(np.sum(sel))
            if n == 0:
                rows.append({"ieta": a, "ipt": b, "n": 0, "sum_w": 0.0,
                             "neff": 0.0, "w_min": None, "w_max": None,
                             "share": 0.0,
                             "out_of_cell_weight_fraction": {
                                 "abs_eta_ge_2p4": 0.0,
                                 "mean_pt_lt_3p5": 0.0,
                                 "mean_pt_ge_200": 0.0}})
                continue
            ws = w[sel]
            sw = float(np.sum(ws))
            neff = float(sw * sw / np.sum(ws * ws)) if sw > 0 else 0.0
            rows.append({
                "ieta": a, "ipt": b, "n": n, "sum_w": sw, "neff": neff,
                "w_min": float(np.min(ws)), "w_max": float(np.max(ws)),
                "share": sw / total if total > 0 else 0.0,
                "out_of_cell_weight_fraction": {
                    "abs_eta_ge_2p4": float(np.sum(ws[eta_out[sel]]) / sw) if sw else 0.0,
                    "mean_pt_lt_3p5": float(np.sum(ws[pt_low[sel]]) / sw) if sw else 0.0,
                    "mean_pt_ge_200": float(np.sum(ws[pt_high[sel]]) / sw) if sw else 0.0,
                },
            })
    return rows


def _usable(rows, slices):
    good = set()
    for s in slices:
        if s.get("fit") is None or float(s.get("n_window", 0)) < 5000:
            continue
        ab = 0.5 * (float(s["abseta"][0]) + float(s["abseta"][1]))
        pt = 0.5 * (float(s["apt"][0]) + float(s["apt"][1]))
        ie, ip = _cell_index(np.array([ab]), np.array([pt]))
        good.add((int(ie[0]), int(ip[0])))
    return [{"ieta": r["ieta"], "ipt": r["ipt"], "neff": r["neff"]}
            for r in rows if r["neff"] >= 100 and (r["ieta"], r["ipt"]) in good]


def _arr(z, region):
    return {k.split("__")[1]: z[k].astype(np.float64)
            for k in z.files if k.startswith(f"{region}__")}


def _round8_stats(z, region, data_pt, slices, accept, mode):
    """One (prior, setting) cell table after acceptance and out-of-grid drop."""
    arr = _arr(z, region)
    pt = arr["pt"]
    pt1, pt2 = arr["pt1"], arr["pt2"]
    eta1, eta2 = arr["eta1"], arr["eta2"]
    grid = pf.build_rw_grid(data_pt, mode, legacy_max=30.0)
    keep = np.ones(pt.size, dtype=bool)
    if accept:
        keep &= pf.fiducial_mask(pt1, eta1, pt2, eta2)
    ie, ip = pf.cell_index(0.5 * (np.abs(eta1) + np.abs(eta2)),
                           0.5 * (pt1 + pt2), "drop")
    keep &= (ie >= 0) & (ip >= 0)
    ptk = pt[keep]
    w = _weight(ptk, _ratio_from_data(data_pt, ptk, grid), grid)
    rows = _cell_rows(eta1[keep], eta2[keep], pt1[keep], pt2[keep], w,
                      cells=(ie[keep], ip[keep]))
    return {
        "n_prior": int(pt.size),
        "n_selected": int(keep.sum()),
        "n_dropped": int((~keep).sum()),
        "grid_GeV": [float(grid[0]), float(grid[-1])],
        "grid_bins": int(grid.size - 1),
        "rows": rows,
        "usable_cells": _usable(rows, slices),
    }


def round8_main(args) -> int:
    """I2: settings (c)/(d), old and QED priors, new output files only."""
    out = Path(args.out)
    md = Path(args.md)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    priors = [("old", Path(args.prior_npz or ZP))]
    qed = Path(args.qed_npz)
    if qed.exists():
        priors.append(("qed", qed))
    report = {
        "settings": {
            "c": {"name": "fixed prior chain", "grid_GeV": [0, 30],
                  "acceptance_selection": True, "out_of_grid": "drop",
                  "reweight_data": "training pair pT sample"},
            "d": {"name": "fixed prior chain, wide grid",
                  "grid_GeV": "1 GeV to 30, then doubling widths",
                  "acceptance_selection": True, "out_of_grid": "drop",
                  "reweight_data": "training pair pT sample"},
        },
        "inputs": {"prior_old": str(priors[0][1]),
                   "prior_qed": str(qed) if qed.exists() else None},
        "regions": {},
    }
    for prior_name, path in priors:
        with np.load(path) as z:
            for region in REGIONS:
                data_pt = _data_pt_training(region)
                slices = summary["regions"][region]["slices"]
                entry = {"n_prior": int(z[f"{region}__pt"].size),
                         "c": _round8_stats(z, region, data_pt, slices, True, "legacy"),
                         "d": _round8_stats(z, region, data_pt, slices, True, "wide")}
                report["regions"].setdefault(region, {})[prior_name] = entry
                print(f"{prior_name} {region}: n {entry['n_prior']}, "
                      f"c selected {entry['c']['n_selected']} usable "
                      f"{len(entry['c']['usable_cells'])}/20, d selected "
                      f"{entry['d']['n_selected']} usable "
                      f"{len(entry['d']['usable_cells'])}/20")
    out.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out}")

    lines = ["# Prior effective sample size after the acceptance fix", "",
             "Settings (c) and (d) select the single-muon acceptance "
             "(pT > 3.5 GeV, |eta| < 2.4) and drop prior pairs outside the "
             "mean-pT grid. (c) uses the legacy 0-30 GeV reweighting grid; "
             "(d) uses a grid that starts at 1 GeV and doubles every four "
             "bins above 30 GeV. Weights are the data/prior pair-pT ratio "
             "from the training sample. N_eff = (sum w)^2 / sum w^2; a cell "
             "is usable when N_eff >= 100 and the data-side fit passes.", ""]
    for region in REGIONS:
        lines += [f"## {region}", ""]
        for prior_name in [p for p, _ in priors]:
            e = report["regions"][region][prior_name]
            lines += [f"### {prior_name} prior", "",
                      f"Prior events {e['n_prior']:,}; c keeps "
                      f"{e['c']['n_selected']:,} ({e['c']['n_dropped']:,} dropped), "
                      f"d keeps {e['d']['n_selected']:,} "
                      f"({e['d']['n_dropped']:,} dropped).", "",
                      "| eta x pT | n (c) | Neff (c) | share (c) | n (d) | "
                      "Neff (d) | share (d) |", "|---|---|---|---|---|---|---|"]
            for rc, rd in zip(e["c"]["rows"], e["d"]["rows"]):
                lines.append(f"| {rc['ieta']},{rc['ipt']} | {rc['n']:,} | "
                             f"{rc['neff']:.1f} | {rc['share']:.2%} | "
                             f"{rd['n']:,} | {rd['neff']:.1f} | {rd['share']:.2%} |")
            lines += ["", f"Usable cells: c {len(e['c']['usable_cells'])}/20, "
                      f"d {len(e['d']['usable_cells'])}/20.", ""]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {md}")
    return 0


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    report = {"settings": {
        "a": {"name": "old ensemble_bias", "grid_GeV": [0, 60],
              "clamp": True, "acceptance_selection": False, "status": "done"},
        "b": {"name": "old training", "grid_GeV": [0, 30],
              "clamp": True, "acceptance_selection": False, "status": "done"},
        "c": {"name": "fixed chain", "grid_GeV": [0, 60],
              "clamp": False, "acceptance_selection": True,
              "status": "BLOCKED", "reason": "H1 stop condition"},
        "d": {"name": "fixed chain, wider grid", "grid_GeV": None,
              "clamp": False, "acceptance_selection": True,
              "status": "BLOCKED", "reason": "H1 stop condition"},
    }, "regions": {}}

    with np.load(ZP) as z:
        for region in REGIONS:
            arr = _arr(z, region)
            pt = arr["pt"]
            pt1, pt2 = arr["pt1"], arr["pt2"]
            eta1, eta2 = arr["eta1"], arr["eta2"]

            grid_a = np.linspace(0.0, 60.0, 61)
            grid_b = np.linspace(0.0, 30.0, 31)
            w_a = _weight(pt, _ratio_from_data(_data_pt_ensemble_bias(region), pt, grid_a), grid_a)
            w_b = _weight(pt, _ratio_from_data(_data_pt_training(region), pt, grid_b), grid_b)

            rows_a = _cell_rows(eta1, eta2, pt1, pt2, w_a)
            rows_b = _cell_rows(eta1, eta2, pt1, pt2, w_b)

            # setting (b): delivered-response reco binning, fixed seed
            sim = FastSimulator(ckpt=None, device="cpu", seed=0, strict=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reco = sim.pair(pt1, eta1, arr["phi1"], arr["q1"],
                                pt2, eta2, arr["phi2"], arr["q2"])
            ie, ip = _cell_index(0.5 * (np.abs(reco["eta1"]) + np.abs(reco["eta2"])),
                                 0.5 * (reco["pt1"] + reco["pt2"]))
            rows_b_reco = _cell_rows(reco["eta1"], reco["eta2"],
                                     reco["pt1"], reco["pt2"], w_b,
                                     cells=(ie, ip))

            slices = summary["regions"][region]["slices"]
            report["regions"][region] = {
                "n_prior": int(pt.size),
                "data_pt_events_a": int(_data_pt_ensemble_bias(region).size),
                "data_pt_events_b": int(_data_pt_training(region).size),
                "a": {"rows": rows_a, "usable_cells": _usable(rows_a, slices)},
                "b": {"rows": rows_b, "usable_cells": _usable(rows_b, slices),
                      "reco_rows": rows_b_reco,
                      "usable_reco_cells": _usable(rows_b_reco, slices)},
                "c": {"status": "BLOCKED", "reason": "H1 stop condition"},
                "d": {"status": "BLOCKED", "reason": "H1 stop condition"},
            }
            ra = report["regions"][region]["a"]
            rb = report["regions"][region]["b"]
            print(f"{region}: prior {pt.size}, data(a) "
                  f"{report['regions'][region]['data_pt_events_a']}, "
                  f"data(b) {report['regions'][region]['data_pt_events_b']}")
            print(f"  a usable {len(ra['usable_cells'])}/20, "
                  f"b usable {len(rb['usable_cells'])}/20, "
                  f"b reco usable {len(rb['usable_reco_cells'])}/20")

    OUT.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {OUT}")

    lines = ["# Prior effective sample size", "",
             "Settings (a) and (b) are the delivered reweighting choices. "
             "Settings (c) and (d) are BLOCKED by the H1 stop condition; no "
             "values are reported for them.", "",
             "The reco column applies the delivered response with the fixed "
             "seed 0 to every prior event and keeps the same importance "
             "weights (no resampling); N_eff uses the same formula in the "
             "reco-assigned cell. Out-of-cell weight is the largest of the "
             "three classes (muon |eta| >= 2.4, mean pT < 3.5 GeV, mean pT "
             ">= 200 GeV).", ""]
    for region in REGIONS:
        r = report["regions"][region]
        lines += [f"## {region}", "",
                  f"Prior events: {r['n_prior']:,}; data pT sample: "
                  f"{r['data_pt_events_a']:,} (a), {r['data_pt_events_b']:,} (b).", "",
                  "| eta x pT | n (a) | Neff (a) | sum w (a) | w range (a) | "
                  "share (a) | n (b) | Neff (b) | Neff reco (b) | "
                  "out-of-cell weight (a) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for ra, rb, rr in zip(r["a"]["rows"], r["b"]["rows"], r["b"]["reco_rows"]):
            o = ra["out_of_cell_weight_fraction"]
            out = max(o["abs_eta_ge_2p4"], o["mean_pt_lt_3p5"], o["mean_pt_ge_200"])
            label = f"{ra['ieta']},{ra['ipt']}"
            wr = ("---" if ra["w_min"] is None
                  else f"{ra['w_min']:.3g}-{ra['w_max']:.3g}")
            lines.append(f"| {label} | {ra['n']:,} | {ra['neff']:.1f} | "
                         f"{ra['sum_w']:.1f} | {wr} | {ra['share']:.2%} | "
                         f"{rb['n']:,} | {rb['neff']:.1f} | "
                         f"{rr['neff']:.1f} | {out:.1%} |")
        lines += ["", f"Usable cells (Neff >= 100 and a data fit): a "
                  f"{len(r['a']['usable_cells'])}/20, b {len(r['b']['usable_cells'])}/20, "
                  f"b reco {len(r['b']['usable_reco_cells'])}/20.", ""]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {MD}")
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--round8", action="store_true",
                    help="compute settings c/d for the old and QED priors")
    ap.add_argument("--prior-npz", default=None)
    ap.add_argument("--qed-npz", default=str(Path(r"D:\otus_program_data\dimuon_anchor\zpriors") /
                                            "dimuon_zprior_qed.npz"))
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" /
                                         "prior_neff_round8.json"))
    ap.add_argument("--md", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs") / "round8_prior_neff.md"))
    args = ap.parse_args()
    if args.round8:
        raise SystemExit(round8_main(args))
    raise SystemExit(main())
