# -*- coding: utf-8 -*-
"""T3 V1: semantics of gen matching in record 12353 (full pass, chunked).

Question list (task book V1):
 1. fraction of reco muons with Muon_genPartIdx >= 0; out-of-range count
 2. nGenPart distribution (0/1/2/3/>=4)
 3. GenPart entries not referenced by any reco object (muon or tau) -> is GenPart
    "matched-particles only"?
 4. pdgId distribution of the GenPart matched by muons, |pdgId|=13 fraction per grid cell
 5. status distribution of matched GenPart; is |pdgId|=13 at status 1?
 6. charge-consistency violation fraction per cell
 7. dR(reco,gen) quantiles; fraction dR>0.1, >0.3; fraction |r_pt|>0.5
 8. one-to-many: events where >=2 reco muons point to the same GenPart
"""
import json
import os
import sys
import time

import awkward as ak
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = r"D:\cms_opendata\12353\DYJetsToLL.root"
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "V1_matching.json")

BRANCHES = [
    "nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_genPartIdx",
    "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId", "GenPart_status",
    "nTau", "Tau_genPartIdx",
]

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
NCELL = (len(ETA_EDGES) - 1) * (len(PT_EDGES) - 1)

DR_BINS = np.linspace(0.0, 5.0, 5001)      # dR histogram, 0..5 (small enough bins)
RPT_BINS = np.linspace(-1.0, 2.0, 1501)    # r_pt histogram, -1..2


def cell_of(pt, eta):
    aeta = np.abs(eta)
    ie = np.searchsorted(ETA_EDGES, aeta, side="right") - 1
    ip = np.searchsorted(PT_EDGES, pt, side="right") - 1
    ok = (ie >= 0) & (ie < len(ETA_EDGES) - 1) & (ip >= 0) & (ip < len(PT_EDGES) - 1)
    cell = np.where(ok, ie * (len(PT_EDGES) - 1) + ip, -1)
    return cell


def main(limit=None, step=1_000_000):
    t_start = time.time()
    n_events = 0
    n_mu = 0
    n_mu_nonneg = 0
    n_mu_oor = 0
    ngp_hist = np.zeros(5, dtype=np.int64)          # 0,1,2,3,>=4
    n_gp_total = 0
    n_gp_unref = 0
    n_gp_unref_events = 0
    pdg_cat = np.zeros(5, dtype=np.int64)            # 13, 11, 211, 321, other
    pdg_cat_abs = np.zeros(5, dtype=np.int64)        # |pdgId| categories: 13,11,211,321,other
    status_counts = {}
    status_13 = {}
    cell_mu = np.zeros(NCELL + 1, dtype=np.int64)    # last index = outside grid
    cell_13 = np.zeros(NCELL + 1, dtype=np.int64)
    cell_charge_bad = np.zeros(NCELL + 1, dtype=np.int64)
    cell_charge_n = np.zeros(NCELL + 1, dtype=np.int64)
    dr_hist = np.zeros(len(DR_BINS) - 1, dtype=np.int64)
    rpt_hist = np.zeros(len(RPT_BINS) - 1, dtype=np.int64)
    n_dr_gt_01 = 0
    n_dr_gt_03 = 0
    n_rpt_gt_05 = 0
    n_dupe_events = 0

    for ch in uproot.iterate(MC + ":Events", expressions=BRANCHES, step_size=step, library="ak"):
        nev = len(ch["nMuon"])
        n_events += nev
        ev_id = np.arange(n_events - nev, n_events, dtype=np.int64)

        n_gp = np.asarray(ak.to_numpy(ch["nGenPart"]), dtype=np.int64)
        n_gp_total += int(n_gp.sum())
        ngp_hist += np.bincount(np.minimum(n_gp, 4), minlength=5)

        mu_idx = ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"]))
        mu_cnt = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
        n_mu += int(mu_cnt.sum())
        nonneg = mu_idx >= 0
        n_mu_nonneg += int(nonneg.sum())

        # ---- unmatched GenPart (referenced by muon or tau) ----
        tau_idx = ak.to_numpy(ak.flatten(ch["Tau_genPartIdx"]))
        tau_cnt = np.asarray(ak.to_numpy(ch["nTau"]), dtype=np.int64)
        gp_off = np.concatenate([[0], np.cumsum(n_gp)])

        ok_mu = nonneg & (mu_idx < np.repeat(n_gp, mu_cnt))
        ok_tau = (tau_idx >= 0) & (tau_idx < np.repeat(n_gp, tau_cnt))
        ref_idx = np.concatenate([mu_idx[ok_mu], tau_idx[ok_tau]])
        ref_ev = np.concatenate([np.repeat(ev_id, mu_cnt)[ok_mu], np.repeat(ev_id, tau_cnt)[ok_tau]])
        n_mu_oor += int((nonneg & (mu_idx >= np.repeat(n_gp, mu_cnt))).sum())
        if ref_idx.size:
            enc = ref_ev * 1_000_000 + ref_idx
            uniq = np.unique(enc)
            uev = (uniq // 1_000_000).astype(np.int64)
            counts = np.bincount(uev - (n_events - nev), minlength=nev)
        else:
            counts = np.zeros(nev, dtype=np.int64)
        unref_per_event = n_gp - counts
        n_gp_unref += int(unref_per_event.sum())
        n_gp_unref_events += int((unref_per_event > 0).sum())

        # ---- matched gen particles: gather gen fields ----
        flat_ev_all = np.repeat(ev_id, mu_cnt)
        sel = ok_mu
        idx_sel = mu_idx[sel]
        ev_sel = flat_ev_all[sel]
        start = gp_off[ev_sel - (n_events - nev)]
        gpos = start + idx_sel
        gpt = ak.to_numpy(ak.flatten(ch["GenPart_pt"]))[gpos]
        geta = ak.to_numpy(ak.flatten(ch["GenPart_eta"]))[gpos]
        gphi = ak.to_numpy(ak.flatten(ch["GenPart_phi"]))[gpos]
        gpdg = ak.to_numpy(ak.flatten(ch["GenPart_pdgId"]))[gpos]
        gstat = ak.to_numpy(ak.flatten(ch["GenPart_status"]))[gpos]

        rpt = ak.to_numpy(ak.flatten(ch["Muon_pt"]))[sel]
        reta = ak.to_numpy(ak.flatten(ch["Muon_eta"]))[sel]
        rphi = ak.to_numpy(ak.flatten(ch["Muon_phi"]))[sel]
        rq = ak.to_numpy(ak.flatten(ch["Muon_charge"]))[sel]

        # pdgId categories (signed for the charge check, abs for the table)
        cat = np.full(gpdg.size, 4, dtype=np.int64)
        apdg = np.abs(gpdg)
        cat[apdg == 13] = 0
        cat[apdg == 11] = 1
        cat[apdg == 211] = 2
        cat[apdg == 321] = 3
        pdg_cat_abs += np.bincount(cat, minlength=5)

        for s in np.unique(gstat):
            status_counts[int(s)] = status_counts.get(int(s), 0) + int((gstat == s).sum())
        m13 = apdg == 13
        if m13.any():
            for s in np.unique(gstat[m13]):
                status_13[int(s)] = status_13.get(int(s), 0) + int((gstat[m13] == s).sum())

        # cells from gen-level pt / |eta|
        cell = cell_of(gpt, geta)
        cell_mu += np.bincount(np.where(cell < 0, NCELL, cell), minlength=NCELL + 1)
        cell_13 += np.bincount(np.where(cell < 0, NCELL, cell)[m13], minlength=NCELL + 1)

        # charge consistency
        gen_chg = -np.sign(gpdg)          # pdgId +13 (mu-) -> charge -1
        bad = np.abs(np.sign(rq) - gen_chg) > 0.1
        cell_charge_n += np.bincount(np.where(cell < 0, NCELL, cell), minlength=NCELL + 1)
        cell_charge_bad += np.bincount(np.where(cell < 0, NCELL, cell)[bad], minlength=NCELL + 1)

        # dR and r_pt
        dphi = (rphi - gphi + np.pi) % (2 * np.pi) - np.pi
        deta = reta - geta
        dr = np.sqrt(deta ** 2 + dphi ** 2)
        dr_hist += np.histogram(dr, bins=DR_BINS)[0]
        r_pt = rpt / gpt - 1.0
        rpt_hist += np.histogram(np.clip(r_pt, -1.0, 2.0), bins=RPT_BINS)[0]
        n_dr_gt_01 += int((dr > 0.1).sum())
        n_dr_gt_03 += int((dr > 0.3).sum())
        n_rpt_gt_05 += int((np.abs(r_pt) > 0.5).sum())

        # one-to-many: >=2 muons in one event pointing to the same GenPart
        if idx_sel.size:
            key = ev_sel * 1_000_000 + idx_sel
            u, cnt = np.unique(key, return_counts=True)
            n_dupe_events += int((cnt >= 2).sum())

        if limit is not None and n_events >= limit:
            break

        if n_events % 5_000_000 == 0:
            print(f"  ... {n_events} events, {time.time() - t_start:.1f}s", flush=True)

    def quant_from_hist(hist, edges, qs):
        c = np.cumsum(hist).astype(float)
        c /= c[-1]
        return [float(np.interp(q, c, edges[1:])) for q in qs]

    dr_q = quant_from_hist(dr_hist, DR_BINS, [0.5, 0.9, 0.99, 0.999])
    tot_mu_sel = int(cell_mu.sum())
    out = {
        "meta": {
            "file": MC,
            "events_read": int(n_events),
            "partial": bool(limit is not None and n_events < 30458871),
            "elapsed_seconds": round(time.time() - t_start, 1),
            "chunk": int(step),
            "grid": {"eta_edges": ETA_EDGES.tolist(), "pt_edges": PT_EDGES.tolist(),
                     "cell_index": "eta_bin * 5 + pt_bin (gen-level pt and |eta|)"},
        },
        "Q1_muon_match": {
            "n_muons": int(n_mu),
            "n_genPartIdx_ge0": int(n_mu_nonneg),
            "fraction_ge0": float(n_mu_nonneg / n_mu) if n_mu else None,
            "n_genPartIdx_out_of_range": int(n_mu_oor),
            "n_genPartIdx_negative": int(n_mu - n_mu_nonneg),
        },
        "Q2_nGenPart": {
            "total_events": int(n_events),
            "0": int(ngp_hist[0]), "1": int(ngp_hist[1]), "2": int(ngp_hist[2]),
            "3": int(ngp_hist[3]), "ge4": int(ngp_hist[4]),
            "mean": float(n_gp_total / n_events) if n_events else None,
        },
        "Q3_unreferenced_GenPart": {
            "n_GenPart_total": int(n_gp_total),
            "n_unreferenced": int(n_gp_unref),
            "fraction_unreferenced": float(n_gp_unref / n_gp_total) if n_gp_total else None,
            "n_events_with_unreferenced": int(n_gp_unref_events),
            "referenced_by": ["Muon_genPartIdx", "Tau_genPartIdx"],
        },
        "Q4_matched_pdgId": {
            "counts_abs_category": {"13": int(pdg_cat_abs[0]), "11": int(pdg_cat_abs[1]),
                                    "211": int(pdg_cat_abs[2]), "321": int(pdg_cat_abs[3]),
                                    "other": int(pdg_cat_abs[4])},
            "fraction_abs13": float(pdg_cat_abs[0] / pdg_cat_abs.sum()) if pdg_cat_abs.sum() else None,
            "per_cell_n_muons": cell_mu.tolist(),
            "per_cell_n_abs13": cell_13.tolist(),
            "per_cell_fraction_abs13": [float(a / b) if b else None for a, b in zip(cell_13, cell_mu)],
            "cell_order": "eta_bin*5+pt_bin, then outside",
        },
        "Q5_status": {
            "status_counts_matched": {str(k): int(v) for k, v in sorted(status_counts.items())},
            "status_counts_abs13": {str(k): int(v) for k, v in sorted(status_13.items())},
        },
        "Q6_charge": {
            "definition": "gen charge = -sign(pdgId); compare sign(reco charge)",
            "n_muons": int(cell_charge_n.sum()),
            "n_inconsistent": int(cell_charge_bad.sum()),
            "fraction_inconsistent": float(cell_charge_bad.sum() / cell_charge_n.sum()) if cell_charge_n.sum() else None,
            "per_cell_n": cell_charge_n.tolist(),
            "per_cell_n_inconsistent": cell_charge_bad.tolist(),
        },
        "Q7_match_quality": {
            "dR_quantiles": {"50": dr_q[0], "90": dr_q[1], "99": dr_q[2], "99.9": dr_q[3]},
            "fraction_dR_gt_0.1": float(n_dr_gt_01 / tot_mu_sel) if tot_mu_sel else None,
            "fraction_dR_gt_0.3": float(n_dr_gt_03 / tot_mu_sel) if tot_mu_sel else None,
            "fraction_abs_rpt_gt_0.5": float(n_rpt_gt_05 / tot_mu_sel) if tot_mu_sel else None,
            "r_pt_definition": "reco_pt/gen_pt - 1",
            "hist_dR_bins": DR_BINS.tolist(),
            "hist_dR": dr_hist.tolist(),
            "hist_rpt_bins": RPT_BINS.tolist(),
            "hist_rpt": rpt_hist.tolist(),
        },
        "Q8_one_to_many": {
            "n_events_with_2plus_muons_same_GenPart": int(n_dupe_events),
            "definition": "unique (event, GenPart index) pairs with multiplicity >= 2",
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["Q1_muon_match", "Q2_nGenPart", "Q3_unreferenced_GenPart"]}, ensure_ascii=False, indent=1))
    print("Q4 fraction_abs13", out["Q4_matched_pdgId"]["fraction_abs13"])
    print("Q5 status_abs13", out["Q5_status"]["status_counts_abs13"])
    print("Q6 fraction_inconsistent", out["Q6_charge"]["fraction_inconsistent"])
    print("Q7", out["Q7_match_quality"]["dR_quantiles"], out["Q7_match_quality"]["fraction_dR_gt_0.1"],
          out["Q7_match_quality"]["fraction_abs_rpt_gt_0.5"])
    print("Q8", out["Q8_one_to_many"])
    print("elapsed", out["meta"]["elapsed_seconds"], "s; wrote", OUT)


if __name__ == "__main__":
    lim = None
    if len(sys.argv) > 1 and sys.argv[1] != "full":
        lim = int(sys.argv[1])
    main(limit=lim)
