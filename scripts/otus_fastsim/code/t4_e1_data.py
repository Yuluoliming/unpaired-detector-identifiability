# -*- coding: utf-8 -*-
"""T4/E1 data side: charge x phi x signed-eta mass structure of J/psi, Upsilon(1S), Z.

Reads the read-only dataset D:\\otus_program_data\\dimuon_anchor\\datasets\\
dimuon_pairs_v1\\part-00xx.npz (19 shards, all OS pairs after pT>3.5, |eta|<2.4), builds the
E1 histograms, fits every bin with the copied anchor fit (code/t4_anchorfit.py) and writes
verify/T4/E1_fit_data.json.

Selection (task book E1):
  J/psi, Upsilon(1S): both muons pT>3.5, |eta|<2.4, opposite charge; mass in the anchor
                      histogram range (2.55-3.60 / 9.00-9.92 GeV).
  Z                 : both muons pT>20,   |eta|<2.4, opposite charge; mass 72-112 GeV.
Reference peak: inclusive fit over the same selection (no eta/phi/charge binning).
delta m/m uses the bin peak minus that reference peak; its error adds the reference-peak
uncertainty in quadrature (the reference uncertainty is common/correlated across bins):
  dmm_err = hypot(mu_err_bin, mu_err_ref) / mu_ref.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402

DSET = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"
OUT = os.path.join(HERE, "..", "verify", "T4", "E1_fit_data.json")
COLS = ("m", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "nMuon", "event_id")


def main():
    t0 = time.time()
    shards = sorted(f for f in os.listdir(DSET) if f.startswith("part-") and f.endswith(".npz"))
    hists = {(r, role): np.zeros(C.hist_shape(r), dtype=np.int64)
             for r in C.RES_LIST for role in ("plus", "minus")}
    incl = {r: np.zeros(len(af.REGIONS[r]["m_edges"]) - 1, dtype=np.int64) for r in C.RES_LIST}
    cav = {r: {"n_pairs_sel": 0, "nmuon": {}, "mult": {}, "n_events_sel": 0} for r in C.RES_LIST}
    n_pairs = 0
    for i, sh in enumerate(shards):
        z = np.load(os.path.join(DSET, sh))
        m = np.asarray(z["m"], dtype=np.float64)
        pt1 = np.asarray(z["pt1"], dtype=np.float64)
        pt2 = np.asarray(z["pt2"], dtype=np.float64)
        eta1 = np.asarray(z["eta1"], dtype=np.float64)
        eta2 = np.asarray(z["eta2"], dtype=np.float64)
        phi1 = np.asarray(z["phi1"], dtype=np.float64)
        phi2 = np.asarray(z["phi2"], dtype=np.float64)
        q1 = np.asarray(z["q1"], dtype=np.int64)
        nmu = np.asarray(z["nMuon"], dtype=np.int64)
        eid = np.asarray(z["event_id"], dtype=np.int64)
        n_pairs += m.size
        pos = q1 > 0
        pt_p = np.where(pos, pt1, pt2)
        pt_m = np.where(pos, pt2, pt1)
        eta_p = np.where(pos, eta1, eta2)
        eta_m = np.where(pos, eta2, eta1)
        phi_p = np.where(pos, phi1, phi2)
        phi_m = np.where(pos, phi2, phi1)
        for res in C.RES_LIST:
            sel = C.selection_mask(res, m, pt_p, eta_p, pt_m, eta_m)
            im = np.searchsorted(af.REGIONS[res]["m_edges"], m[sel], side="right") - 1
            n_m = incl[res].size
            ok = (im >= 0) & (im < n_m)
            incl[res] += np.bincount(im[ok], minlength=n_m)
            C.add_pairs(hists[(res, "plus")], res, m, pt_p, eta_p, phi_p, sel)
            C.add_pairs(hists[(res, "minus")], res, m, pt_m, eta_m, phi_m, sel)
            # caveats: event multiplicity and nMuon composition of the selected pairs
            c = cav[res]
            c["n_pairs_sel"] += int(sel.sum())
            if np.any(sel):
                v, cnt = np.unique(eid[sel], return_counts=True)
                c["n_events_sel"] += int(v.size)
                for k in np.unique(cnt):
                    c["mult"][str(int(k))] = c["mult"].get(str(int(k)), 0) + int((cnt == k).sum())
                nn = np.minimum(nmu[sel], 6)
                for k in np.unique(nn):
                    c["nmuon"][str(int(k))] = c["nmuon"].get(str(int(k)), 0) + int((nn == k).sum())
        if (i + 1) % 5 == 0 or i + 1 == len(shards):
            print("  read %2d/%d shards  pairs=%d  %.1fs" % (i + 1, len(shards), n_pairs,
                                                            time.time() - t0), flush=True)
    t_read = time.time() - t0
    for r in C.RES_LIST:
        c = cav[r]
        n_sel = c["n_pairs_sel"] or 1
        c["mult"] = {k: c["mult"][k] for k in sorted(c["mult"], key=int)}
        c["nmuon"] = {k: c["nmuon"][k] for k in sorted(c["nmuon"], key=int)}
        c["pairs_per_event_mean"] = c["n_pairs_sel"] / max(c["n_events_sel"], 1)
        multi = {k: v for k, v in c["mult"].items() if int(k) >= 2}
        n_multi_pairs = sum(int(k) * v for k, v in multi.items())
        c["frac_pairs_in_multi_pair_events"] = n_multi_pairs / n_sel

    # ---- reference fits and bin fits ------------------------------------- #
    refs, bins, timing = {}, {}, {}
    for res in C.RES_LIST:
        t1 = time.time()
        ref, bl = C.fit_all(res, incl[res], hists, tag="data")
        timing[res] = round(time.time() - t1, 1)
        refs[res] = ref
        bins[res] = bl
        n_ok = sum(1 for b in bl if b["converged"])
        print("%-6s ref n=%d mu=%.6f+-%.6f  bins=%d/%d converged  %.1fs" % (
            res, ref["n_window"], ref.get("mu", float("nan")), ref.get("mu_err", float("nan")),
            n_ok, len(bl), timing[res]), flush=True)

    anchor = {"jpsi": {"mu": 3.092916, "mu_err": 0.000074, "n_window": 6760474,
                       "sigma": 0.031224},
              "ups1s": {"mu": 9.446921, "mu_err": 0.000424, "n_window": 1061280,
                        "sigma": 0.084346}}
    val = {}
    for k, a in anchor.items():
        val[k] = {"anchor_mu": a["mu"], "mine_mu": refs[k].get("mu"),
                  "diff_mu": (refs[k].get("mu", float("nan")) - a["mu"]),
                  "anchor_n_window": a["n_window"], "mine_n_window": refs[k]["n_window"],
                  "anchor_sigma": a["sigma"], "mine_sigma": refs[k].get("sigma")}

    meta = {
        "task": "T4 E1 data side: charge x phi x signed-eta mass structure",
        "dataset": DSET,
        "dataset_source_note": "dimuon_anchor pair dataset (2012 DoubleMuParked B+C, "
                               "already preselected pT>3.5, |eta|<2.4, OS in manifest.json)",
        "n_shards": len(shards),
        "n_pairs_total": int(n_pairs),
        "selection": {
            "jpsi": "both muons pT>3.5, |eta|<2.4, opposite charge, 2.55<=m<3.60 GeV",
            "ups1s": "both muons pT>3.5, |eta|<2.4, opposite charge, 9.00<=m<9.92 GeV",
            "z": "both muons pT>20, |eta|<2.4, opposite charge, 72<=m<112 GeV",
            "charge_tag": "mu+ = q=+1 muon of the pair, mu- = q=-1 muon (q1 is not ordered)",
            "data_vs_mc_note": "DATA uses all OS pairs of the dataset (it is an all-pairs "
                               "ntuple, the 'two leading-pT muons' per event cannot be "
                               "reconstructed from it); MC uses the T3 V6 leading-two-muon "
                               "selection.  See caveats.",
        },
        "bins": {"a": "mu+ phi 12 x signed-eta 4 (-2.4,-1.2,0,1.2,2.4), no mu- condition",
                 "b": "same as (a) with mu-",
                 "c": "mu+ signed-eta 8 (-2.4,-1.8,...,2.4); J/psi also split tagged-muon "
                      "pT 3.5-8 / 8-40 GeV",
                 "d": "same as (c) with mu-"},
        "fit_model": {
            "source": "code/t4_anchorfit.py, copied from dimuon_anchor/code/measure_anchor.py",
            "jpsi_ups1s": "Gaussian + quadratic background (unweighted least squares on "
                          "binned counts, as in the anchor fit)",
            "z": "Voigt (sigma = Gaussian part, gamma = Lorentzian part) + quadratic "
                 "background, natural width 2.4952 GeV",
            "windows": {"jpsi": list(af.REGIONS["jpsi"]["fit"]),
                        "ups1s": list(af.REGIONS["ups1s"]["fit"]),
                        "z": list(af.REGIONS["z"]["fit"])},
            "converged_definition": "finite mu/sigma with mu_err>0, sigma>0 and "
                                    "mu inside the fit window",
        },
        "delta_m_over_m": "dmm = (mu_bin - mu_ref)/mu_ref with mu_ref = inclusive fit of "
                          "the same resonance/selection; dmm_err = hypot(mu_err_bin, "
                          "mu_err_ref)/mu_ref (reference uncertainty is common to all bins "
                          "and therefore correlated, not an independent per-bin error)",
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "platform": platform.platform()},
        "timing_s": {"read": round(t_read, 1), "fits": timing},
    }
    out = {"meta": meta, "reference": refs, "bins": bins, "caveats": cav,
           "validation_vs_anchor_table": val}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("total %.1fs -> %s" % (time.time() - t0, os.path.abspath(OUT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
