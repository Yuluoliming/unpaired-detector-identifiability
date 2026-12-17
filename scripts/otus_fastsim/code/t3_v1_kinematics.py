# -*- coding: utf-8 -*-
"""T3 V1 kinematics: unique gen muon (|pdgId|=13, status 1) pT/|eta| spectra,
split by whether the particle is referenced by any reco muon. Needed to judge
whether the unreferenced ~19% are outside the reco acceptance or genuinely lost."""
import json
import os

import awkward as ak
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = r"D:\cms_opendata\12353\DYJetsToLL.root"
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "V1_efficiency_kinematics.json")

PT_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 5.0, 8.0, 15.0, 40.0, 200.0, 1000.0])
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.1, 2.4, 2.6, 3.0, 5.0])
BR = ["nMuon", "Muon_pt", "Muon_eta", "Muon_genPartIdx",
      "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId", "GenPart_status"]


def main():
    h_pt_ref = np.zeros(len(PT_EDGES) - 1, dtype=np.int64)
    h_pt_unref = np.zeros(len(PT_EDGES) - 1, dtype=np.int64)
    h_eta_ref = np.zeros(len(ETA_EDGES) - 1, dtype=np.int64)
    h_eta_unref = np.zeros(len(ETA_EDGES) - 1, dtype=np.int64)
    h_pt_reco = np.zeros(len(PT_EDGES) - 1, dtype=np.int64)
    h_eta_reco = np.zeros(len(ETA_EDGES) - 1, dtype=np.int64)
    n_ev = 0
    n_ref = n_unref = 0
    n_unref_in_acc = 0
    n_pair_events = 0
    n_pair_events_both_ref = 0

    with uproot.open(MC) as f:
        for ch in f["Events"].iterate(BR, step_size=1_000_000, library="ak"):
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

            idx = ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"])).astype(np.int64)
            mu_ev = np.repeat(np.arange(ev0, ev0 + nev, dtype=np.int64), mu_cnt)
            ref = np.zeros(int(gp_cnt.sum()), dtype=bool)
            if idx.size:
                ref[gp_off[mu_ev - ev0] + idx] = True

            # dedupe within event on (pdgId, pt, eta, phi, status)
            keys = np.stack([ev_gp.astype(np.float64), gpdg.astype(np.float64),
                             np.round(gpt, 4), np.round(geta, 4), np.round(gphi, 4),
                             gst.astype(np.float64)], axis=1)
            order = np.lexsort((keys[:, 5], keys[:, 4], keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))
            ks = keys[order]
            newg = np.ones(len(order), dtype=bool)
            newg[1:] = np.any(ks[1:] != ks[:-1], axis=1)
            gid_sorted = np.cumsum(newg) - 1
            gid = np.empty(len(order), dtype=np.int64)
            gid[order] = gid_sorted
            ng = int(gid_sorted[-1]) + 1
            group_ref = np.zeros(ng, dtype=bool)
            np.maximum.at(group_ref, gid, ref)
            rep = np.zeros(ng, dtype=np.int64)
            rep[gid] = np.arange(len(gid))

            ap = np.abs(gpdg[rep])
            ist = gst[rep]
            m = (ap == 13) & (ist == 1)
            rp = gpt[rep][m]
            re = np.abs(geta[rep][m])
            rf = group_ref[m]
            n_ref += int(rf.sum())
            n_unref += int((~rf).sum())
            h_pt_ref += np.histogram(rp[rf], bins=PT_EDGES)[0]
            h_pt_unref += np.histogram(rp[~rf], bins=PT_EDGES)[0]
            h_eta_ref += np.histogram(re[rf], bins=ETA_EDGES)[0]
            h_eta_unref += np.histogram(re[~rf], bins=ETA_EDGES)[0]
            n_unref_in_acc += int(((~rf) & (rp > 3.5) & (re < 2.4)).sum())

            # events with exactly two unique gen muons: are both referenced?
            ev_of_mu = ev_gp[rep][m]
            cnt = np.bincount(ev_of_mu - ev0, minlength=nev)
            two = cnt == 2
            if two.any():
                # accumulate referenced-count for events with two unique muons
                refcount = np.bincount(ev_of_mu[rf] - ev0, minlength=nev)
                n_pair_events += int(two.sum())
                n_pair_events_both_ref += int((two & (refcount == 2)).sum())

            rpt = ak.to_numpy(ak.flatten(ch["Muon_pt"])).astype(np.float64)
            reta = np.abs(ak.to_numpy(ak.flatten(ch["Muon_eta"])))
            h_pt_reco += np.histogram(rpt, bins=PT_EDGES)[0]
            h_eta_reco += np.histogram(reta, bins=ETA_EDGES)[0]

    out = {
        "definition": "unique gen muon = per-event dedupe on (pdgId, pt, eta, phi, status); only |pdgId|=13, status=1",
        "n_events": int(n_ev),
        "n_unique_gen_mu_referenced": int(n_ref),
        "n_unique_gen_mu_unreferenced": int(n_unref),
        "n_unreferenced_with_pt_gt_3p5_and_abseta_lt_2p4": int(n_unref_in_acc),
        "pt_edges": PT_EDGES.tolist(),
        "abseta_edges": ETA_EDGES.tolist(),
        "hist_gen_mu_referenced_pt": h_pt_ref.tolist(),
        "hist_gen_mu_unreferenced_pt": h_pt_unref.tolist(),
        "hist_gen_mu_referenced_abseta": h_eta_ref.tolist(),
        "hist_gen_mu_unreferenced_abseta": h_eta_unref.tolist(),
        "hist_reco_mu_pt": h_pt_reco.tolist(),
        "hist_reco_mu_abseta": h_eta_reco.tolist(),
        "events_with_exactly_2_unique_gen_mu": int(n_pair_events),
        "of_those_both_referenced": int(n_pair_events_both_ref),
        "note": "reco acceptance of this ntuple is not documented; the pT>3.5, |eta|<2.4 check is [inferred].",
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("n_events", "n_unique_gen_mu_referenced",
                                          "n_unique_gen_mu_unreferenced",
                                          "n_unreferenced_with_pt_gt_3p5_and_abseta_lt_2p4",
                                          "events_with_exactly_2_unique_gen_mu",
                                          "of_those_both_referenced")}, ensure_ascii=False, indent=1))
    print("pt ref  ", h_pt_ref.tolist())
    print("pt unref", h_pt_unref.tolist())
    print("eta ref ", h_eta_ref.tolist())
    print("eta unref", h_eta_unref.tolist())
    print("pt reco ", h_pt_reco.tolist())
    print("eta reco", h_eta_reco.tolist())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
