# -*- coding: utf-8 -*-
"""T3 V1 diagnostics #2: duplication structure, unreferenced GenPart composition,
and whether 'wrong' matches can be repaired by dR re-matching inside the event."""
import json
import os
import sys

import awkward as ak
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = r"D:\cms_opendata\12353\DYJetsToLL.root"
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "V1_diagnostics2.json")
BR = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_genPartIdx",
      "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId", "GenPart_status"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000


def main():
    n_ev = 0
    n_gp = 0
    n_gp_dup = 0                      # entries identical (pdgId, pt to 4 decimals, eta, phi) to an earlier entry in the same event
    unref_cat = np.zeros(6, dtype=np.int64)   # |13|st1, |13|st_other, |11|, |15|, other st1, other st2/other
    unref_total = 0
    # for |13| matches with dR>0.3: is there another gen muon in the event within dR<0.05?
    n_bad_mu = 0
    n_bad_repairable = 0
    n_bad_other_mu_near = 0
    dR_hist_bad = np.zeros(200, dtype=np.int64)

    with uproot.open(MC) as f:
        for ch in f["Events"].iterate(BR, step_size=500_000, library="ak", entry_stop=N):
            nev = len(ch["nMuon"])
            ev0 = n_ev
            n_ev += nev
            mu_cnt = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
            gp_cnt = np.asarray(ak.to_numpy(ch["nGenPart"]), dtype=np.int64)
            n_gp += int(gp_cnt.sum())

            gpt = ak.to_numpy(ak.flatten(ch["GenPart_pt"]))
            geta = ak.to_numpy(ak.flatten(ch["GenPart_eta"]))
            gphi = ak.to_numpy(ak.flatten(ch["GenPart_phi"]))
            gpdg = ak.to_numpy(ak.flatten(ch["GenPart_pdgId"]))
            gst = ak.to_numpy(ak.flatten(ch["GenPart_status"]))
            gp_off = np.concatenate([[0], np.cumsum(gp_cnt)])

            # --- duplication: same (pdgId, pt rounded, eta, phi) repeated within event ---
            key = np.stack([gpdg, np.round(gpt, 3), np.round(geta, 3), np.round(gphi, 3)], axis=1)
            ev_of_gp = np.repeat(np.arange(ev0, ev0 + nev, dtype=np.int64), gp_cnt)
            order = np.lexsort((key[:, 3], key[:, 2], key[:, 1], key[:, 0], ev_of_gp))
            ks, kk, ke = key[order], ev_of_gp[order], None
            same = np.zeros(len(order), dtype=bool)
            same[1:] = (np.all(ks[1:] == ks[:-1], axis=1)) & (ev_of_gp[order][1:] == ev_of_gp[order][:-1])
            n_gp_dup += int(same.sum())

            # --- referenced set ---
            mu_idx = ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"]))
            mu_ev = np.repeat(np.arange(ev0, ev0 + nev, dtype=np.int64), mu_cnt)
            ref = np.unique(mu_ev * 1_000_000 + mu_idx.astype(np.int64))
            ref_ev = (ref // 1_000_000).astype(np.int64)
            ref_idx = (ref % 1_000_000).astype(np.int64)
            seen = np.zeros(int(gp_cnt.sum()), dtype=bool)
            if ref.size:
                base = gp_off[ref_ev - ev0]
                seen[base + ref_idx] = True
            unref = ~seen
            unref_total += int(unref.sum())
            up, ue, uphi, ust = gpdg[unref], geta[unref], gphi[unref], gst[unref]
            ap = np.abs(up)
            unref_cat[0] += int(((ap == 13) & (ust == 1)).sum())
            unref_cat[1] += int(((ap == 13) & (ust != 1)).sum())
            unref_cat[2] += int((ap == 11).sum())
            unref_cat[3] += int((ap == 15).sum())
            unref_cat[4] += int(((ust == 1) & (ap != 13) & (ap != 11) & (ap != 15)).sum())
            unref_cat[5] += int(((ust != 1) & (ap != 13) & (ap != 15)).sum())

            # --- can bad |13| matches be repaired by nearest same-charge gen muon? ---
            rpt = ak.to_numpy(ak.flatten(ch["Muon_pt"]))
            reta = ak.to_numpy(ak.flatten(ch["Muon_eta"]))
            rphi = ak.to_numpy(ak.flatten(ch["Muon_phi"]))
            rq = ak.to_numpy(ak.flatten(ch["Muon_charge"]))
            start = gp_off[mu_ev - ev0]
            gpos = start + mu_idx
            m13 = np.abs(gpdg[gpos]) == 13
            dphi = (rphi - gphi[gpos] + np.pi) % (2 * np.pi) - np.pi
            dr = np.sqrt((reta - geta[gpos]) ** 2 + dphi ** 2)
            bad = m13 & (dr > 0.3)
            n_bad_mu += int(bad.sum())
            dR_hist_bad += np.histogram(np.clip(dr[bad], 0, 2), bins=np.linspace(0, 2, 201))[0]
            # among bad ones, nearest gen muon (same charge sign) in event
            for j in np.where(bad)[0][:20000]:
                e = mu_ev[j] - ev0
                lo, hi = gp_off[e], gp_off[e + 1]
                cand = (np.abs(gpdg[lo:hi]) == 13) & (np.sign(-gpdg[lo:hi]) == np.sign(rq[j]))
                if not cand.any():
                    continue
                dphi2 = (rphi[j] - gphi[lo:hi][cand] + np.pi) % (2 * np.pi) - np.pi
                dr2 = np.sqrt((reta[j] - geta[lo:hi][cand]) ** 2 + dphi2 ** 2)
                if dr2.min() < 0.05:
                    n_bad_repairable += 1
                else:
                    n_bad_other_mu_near += 1

    out = {
        "n_events": int(n_ev),
        "n_GenPart_entries": int(n_gp),
        "n_exact_duplicate_entries": int(n_gp_dup),
        "fraction_exact_duplicate": float(n_gp_dup / n_gp) if n_gp else None,
        "unreferenced_GenPart": {
            "total": int(unref_total),
            "abs13_status1": int(unref_cat[0]),
            "abs13_status_not1": int(unref_cat[1]),
            "abs11": int(unref_cat[2]),
            "abs15": int(unref_cat[3]),
            "other_status1": int(unref_cat[4]),
            "other_status_not1_no15": int(unref_cat[5]),
        },
        "bad_matches_abs13_dR_gt_0.3": {
            "n_checked_muons": int(n_bad_mu),
            "n_with_same_charge_gen_muon_within_dR_0.05": int(n_bad_repairable),
            "n_without": int(n_bad_other_mu_near),
            "note": "repair check limited to first 20000 bad muons per chunk",
            "dR_hist_bins": np.linspace(0, 2, 201).tolist(),
            "dR_hist": dR_hist_bad.tolist(),
        },
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
