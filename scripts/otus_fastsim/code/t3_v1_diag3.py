# -*- coding: utf-8 -*-
"""T3 V1 diagnostics #3: deduplicate GenPart within an event (identical pdgId/pt/eta/phi/status)
and re-test the 'unreferenced' question at unique-particle level; also test whether unreferenced
unique muons are duplicates of matched ones (dR~0) or genuine unmatched muons (dR large)."""
import json
import os
import sys

import awkward as ak
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = r"D:\cms_opendata\12353\DYJetsToLL.root"
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "V1_diagnostics3.json")
BR = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_genPartIdx",
      "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId", "GenPart_status"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
MAX_DR_SAMPLE = 20000


def main():
    n_ev = 0
    n_unique = {"13_st1": 0, "13_st1_ref": 0, "11": 0, "11_ref": 0, "15": 0, "15_ref": 0}
    dr_unref = []           # dR from unreferenced unique gen muon to nearest reco muon in same event
    n_unref_mu_events = 0
    n_events_with_2_unique_mu = 0

    with uproot.open(MC) as f:
        for ch in f["Events"].iterate(BR, step_size=500_000, library="ak", entry_stop=N):
            nev = len(ch["nMuon"])
            ev0 = n_ev
            n_ev += nev
            mu_cnt = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
            gp_cnt = np.asarray(ak.to_numpy(ch["nGenPart"]), dtype=np.int64)
            gp_off = np.concatenate([[0], np.cumsum(gp_cnt)])
            ev_gp = np.repeat(np.arange(ev0, ev0 + nev, dtype=np.int64), gp_cnt)

            gpt = ak.to_numpy(ak.flatten(ch["GenPart_pt"])).astype(np.float64)
            geta = ak.to_numpy(ak.flatten(ch["GenPart_eta"])).astype(np.float64)
            gphi = ak.to_numpy(ak.flatten(ch["GenPart_phi"])).astype(np.float64)
            gpdg = ak.to_numpy(ak.flatten(ch["GenPart_pdgId"]))
            gst = ak.to_numpy(ak.flatten(ch["GenPart_status"]))

            mu_idx = ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"])).astype(np.int64)
            mu_ev = np.repeat(np.arange(ev0, ev0 + nev, dtype=np.int64), mu_cnt)

            # referenced flag per entry
            ref = np.zeros(gp_cnt.sum(), dtype=bool)
            if mu_idx.size:
                ref[(gp_off[mu_ev - ev0] + mu_idx)] = True

            # dedupe key: (event, pdgId, pt, eta, phi) rounded
            kpt = np.round(gpt, 4)
            ket = np.round(geta, 4)
            kphi = np.round(gphi, 4)
            # hash-free unique via structured array sort
            keys = np.stack([ev_gp.astype(np.float64), gpdg.astype(np.float64), kpt, ket, kphi], axis=1)
            order = np.lexsort((keys[:, 4], keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))
            k_sorted = keys[order]
            new_group = np.ones(len(order), dtype=bool)
            new_group[1:] = np.any(k_sorted[1:] != k_sorted[:-1], axis=1)
            gid_sorted = np.cumsum(new_group) - 1
            gid = np.empty(len(order), dtype=np.int64)
            gid[order] = gid_sorted
            n_groups = int(gid_sorted[-1]) + 1

            group_ref = np.zeros(n_groups, dtype=bool)
            np.maximum.at(group_ref, gid, ref)

            # representative entry per group
            rep = np.zeros(n_groups, dtype=np.int64)
            rep[gid] = np.arange(len(gid))
            g_pdg = gpdg[rep]
            g_st = gst[rep]
            ap = np.abs(g_pdg)
            m13 = (ap == 13) & (g_st == 1)
            n_unique["13_st1"] += int(m13.sum())
            n_unique["13_st1_ref"] += int((m13 & group_ref).sum())
            m11 = ap == 11
            n_unique["11"] += int(m11.sum())
            n_unique["11_ref"] += int((m11 & group_ref).sum())
            m15 = ap == 15
            n_unique["15"] += int(m15.sum())
            n_unique["15_ref"] += int((m15 & group_ref).sum())

            # two unique muons in one event?
            mu_per_ev = np.bincount(ev_gp[rep][m13] - ev0, minlength=nev)
            n_events_with_2_unique_mu += int((mu_per_ev >= 2).sum())

            # dR from unreferenced unique muons to nearest reco muon (sampled events)
            unref_mu = m13 & (~group_ref)
            if unref_mu.any() and len(dr_unref) < MAX_DR_SAMPLE:
                idx_u = rep[unref_mu]
                evs = ev_gp[idx_u]
                rpt = ak.to_numpy(ak.flatten(ch["Muon_pt"]))
                reta = ak.to_numpy(ak.flatten(ch["Muon_eta"]))
                rphi = ak.to_numpy(ak.flatten(ch["Muon_phi"]))
                for j, e in enumerate(evs):
                    lo, hi = gp_off[e - ev0], gp_off[e - ev0 + 1]
                    # reco muons of event e: need local index
                    mstart = np.concatenate([[0], np.cumsum(mu_cnt)])[e - ev0]
                    mend = mstart + mu_cnt[e - ev0]
                    if mstart == mend:
                        dr_unref.append(float("inf"))
                        continue
                    dphi = (rphi[mstart:mend] - gphi[idx_u[j]] + np.pi) % (2 * np.pi) - np.pi
                    d = np.sqrt((reta[mstart:mend] - geta[idx_u[j]]) ** 2 + dphi ** 2)
                    dr_unref.append(float(d.min()))
                    n_unref_mu_events += 1
                    if len(dr_unref) >= MAX_DR_SAMPLE:
                        break

    dr = np.asarray([x for x in dr_unref if np.isfinite(x)])
    out = {
        "n_events": int(n_ev),
        "unique_particles": {
            "abs13_status1": n_unique["13_st1"],
            "abs13_status1_referenced": n_unique["13_st1_ref"],
            "abs13_status1_unreferenced": n_unique["13_st1"] - n_unique["13_st1_ref"],
            "abs11": n_unique["11"], "abs11_referenced": n_unique["11_ref"],
            "abs15": n_unique["15"], "abs15_referenced": n_unique["15_ref"],
        },
        "events_with_2plus_unique_muons": int(n_events_with_2_unique_mu),
        "unreferenced_unique_muons_dR_to_nearest_reco_mu": {
            "n_sampled": int(dr.size),
            "n_events_without_reco_mu": int(len(dr_unref) - dr.size),
            "quantiles": {str(q): float(np.quantile(dr, q)) for q in (0.1, 0.5, 0.9, 0.99)} if dr.size else None,
            "fraction_dR_lt_0.01": float((dr < 0.01).mean()) if dr.size else None,
            "fraction_dR_gt_0.3": float((dr > 0.3).mean()) if dr.size else None,
            "note": "inf (no reco muon in event) excluded from quantiles",
        },
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
