"""Q15: does the closure survive a coarser cell definition?

The delivered closure uses the 4x5 (|eta|, mean-pT) grid that defined the
anchors.  That grid is one choice; if the pass count depends on it, the number
is an artifact of the cell edges rather than a model property.  This script
merges the fine cells into a 2x3 grid (|eta| 0-1.2, 1.2-2.4; mean pT 3.5-5,
5-15, 15-200 GeV), rebuilds the data histogram by summing the fine cells, and
reruns the same simulation/fit pipeline on the coarse cells.  No new model is
trained.

Run: python code/ml/coarse_cell_closure.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.fastsim import FastSimulator, DELIVERED  # noqa: E402
from ml.validate_hist import (ANCHOR_FIT, HISTS, load_kinematics,
                              simulate_slice)  # noqa: E402
from ml.validate_perbin import ETA_EDGES, PT_EDGES, fit_peak, TOLERANCE  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "coarse_cell_closure.json"
# merged fine bins: eta 0-1.2 / 1.2-2.4, pT 3.5-5 / 5-15 / 15-200
COARSE_ETA = [(0, 2), (2, 4)]
COARSE_PT = [(0, 1), (1, 3), (3, 5)]
MIN_DATA = 10_000
N_RESAMPLE = 120_000


def main() -> int:
    sim = FastSimulator(str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED), device="cpu", seed=31415)
    hz = np.load(HISTS)
    rng = np.random.default_rng(2024)
    report = {"checkpoint": DELIVERED, "n_resample": N_RESAMPLE,
              "coarse_eta_edges": [0.0, 1.2, 2.4],
              "coarse_pt_edges": [3.5, 5.0, 15.0, 200.0],
              "tolerance": TOLERANCE, "regions": {}}
    all_rows = []
    for region in ("jpsi", "psi2s", "ups1s"):
        h = hz[f"h_{region}"]
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        m0 = RESONANCES[region].mass
        fit_w = ANCHOR_FIT[region]
        kin = load_kinematics(float(edges[0]), float(edges[-1]), 400_000, "all")
        abseta = 0.5 * (np.abs(kin["eta1"]) + np.abs(kin["eta2"]))
        apt = 0.5 * (kin["pt1"] + kin["pt2"])
        rows = []
        for ie, (e0, e1) in enumerate(COARSE_ETA):
            for ip, (p0, p1) in enumerate(COARSE_PT):
                hd = h[:, e0:e1, p0:p1].sum(axis=(1, 2)).astype(np.float64)
                n_data = int(hd.sum())
                if n_data < MIN_DATA:
                    continue
                idx = np.flatnonzero((abseta >= ETA_EDGES[e0])
                                     & (abseta < ETA_EDGES[e1])
                                     & (apt >= PT_EDGES[p0])
                                     & (apt < PT_EDGES[p1]))
                if idx.size < 200:
                    continue
                fd = fit_peak(hd, centers, *fit_w, m0)
                if fd is None:
                    continue
                r = simulate_slice(sim, kin, idx, m0, N_RESAMPLE, rng)
                ab_r = 0.5 * (np.abs(r["eta1"]) + np.abs(r["eta2"]))
                ap_r = 0.5 * (r["pt1"] + r["pt2"])
                keep = ((ab_r >= ETA_EDGES[e0]) & (ab_r < ETA_EDGES[e1])
                        & (ap_r >= PT_EDGES[p0]) & (ap_r < PT_EDGES[p1]))
                n_keep = int(keep.sum())
                if n_keep < 500:
                    continue
                hs = np.histogram(r["m"][keep], bins=edges)[0].astype(np.float64)
                nb = hd.size
                kk = max(3, int(0.15 * nb))
                bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
                signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
                hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
                fs = fit_peak(hs, centers, *fit_w, m0)
                if fs is None:
                    continue
                ratio = fs["sigma"] / fd["sigma"]
                rows.append({"region": region, "ieta": ie, "ipt": ip,
                             "abseta": [float(ETA_EDGES[e0]), float(ETA_EDGES[e1])],
                             "apt": [float(PT_EDGES[p0]), float(PT_EDGES[p1])],
                             "n_data": n_data, "n_kin": int(idx.size),
                             "n_sim_kept": n_keep,
                             "sigma_data_MeV": fd["sigma"] * 1000,
                             "sigma_sim_MeV": fs["sigma"] * 1000,
                             "sigma_err_rel": float(fd["sigma_err"] / fd["sigma"]),
                             "ratio": float(ratio), "dev": float(abs(ratio - 1.0))})
        good = [x for x in rows if x["sigma_err_rel"] <= 0.25]
        n_pass = int(sum(1 for x in rows if x["dev"] <= TOLERANCE))
        med = float(np.median([x["ratio"] for x in rows])) if rows else float("nan")
        n_pass_good = int(sum(1 for x in good if x["dev"] <= TOLERANCE))
        med_good = float(np.median([x["ratio"] for x in good])) if good else float("nan")
        report["regions"][region] = {"n_bins": len(rows), "n_pass": n_pass,
                                     "median_ratio": med,
                                     "n_bins_fit_quality": len(good),
                                     "n_pass_fit_quality": n_pass_good,
                                     "median_ratio_fit_quality": med_good,
                                     "rows": rows}
        all_rows.extend(rows)
        print(f"{region}: {n_pass}/{len(rows)} pass, median {med:.3f}; "
              f"quality-gated {n_pass_good}/{len(good)} median {med_good:.3f}")
    total = len(all_rows)
    passed = int(sum(1 for x in all_rows if x["dev"] <= TOLERANCE))
    good_all = [x for x in all_rows if x["sigma_err_rel"] <= 0.25]
    passed_good = int(sum(1 for x in good_all if x["dev"] <= TOLERANCE))
    report["overall"] = {"n_bins": total, "n_pass": passed,
                         "pass_fraction": passed / total if total else float("nan"),
                         "n_bins_fit_quality": len(good_all),
                         "n_pass_fit_quality": passed_good,
                         "pass_fraction_fit_quality": (passed_good / len(good_all)
                                                       if good_all else float("nan"))}
    report["note"] = ("coarse cells merge the anchor grid; the comparison is a "
                      "cell-definition sensitivity check, not a replacement for the "
                      "delivered 36-slice closure")
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"OVERALL COARSE: {passed}/{total}; quality-gated {passed_good}/{len(good_all)}")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())