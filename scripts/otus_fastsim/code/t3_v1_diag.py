# -*- coding: utf-8 -*-
"""T3 V1 diagnostics: dump a few events, and characterise matched GenPart by pdgId/status."""
import json
import os
import sys

import awkward as ak
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = r"D:\cms_opendata\12353\DYJetsToLL.root"
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "V1_diagnostics.json")

BR = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_genPartIdx",
      "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId", "GenPart_status"]

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5_000_000


def main():
    samples = []
    pdg_hist = {}          # (status, pdgId) -> count
    cat_dr = {}            # category -> list of dR (float32)
    cat_charge_bad = {}
    cat_count = {}
    dr_pairs = []

    n_ev = 0
    with uproot.open(MC) as f:
        tree = f["Events"]
        for ch in tree.iterate(BR, step_size=500_000, library="ak", entry_stop=N):
            n_ev += len(ch["nMuon"])
            if len(samples) < 200:
                left = 200 - len(samples)
                for i in range(min(left, len(ch["nMuon"]))):
                    rec = {"event_index": int(n_ev - len(ch["nMuon"]) + i)}
                    rec["gen"] = [
                        {"i": int(k), "pdgId": int(ch["GenPart_pdgId"][i][k]),
                         "status": int(ch["GenPart_status"][i][k]),
                         "pt": round(float(ch["GenPart_pt"][i][k]), 3),
                         "eta": round(float(ch["GenPart_eta"][i][k]), 3),
                         "phi": round(float(ch["GenPart_phi"][i][k]), 3)}
                        for k in range(int(ch["nGenPart"][i]))
                    ]
                    rec["muons"] = [
                        {"pt": round(float(ch["Muon_pt"][i][k]), 3),
                         "eta": round(float(ch["Muon_eta"][i][k]), 3),
                         "phi": round(float(ch["Muon_phi"][i][k]), 3),
                         "q": int(ch["Muon_charge"][i][k]),
                         "genPartIdx": int(ch["Muon_genPartIdx"][i][k])}
                        for k in range(int(ch["nMuon"][i]))
                    ]
                    samples.append(rec)

            n_mu = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
            mu_idx = ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"]))
            flat_ev = np.repeat(np.arange(len(n_mu)), n_mu)
            start = np.concatenate([[0], np.cumsum(np.asarray(ak.to_numpy(ch["nGenPart"]), dtype=np.int64))])[flat_ev]
            gpos = start + mu_idx
            gpdg = ak.to_numpy(ak.flatten(ch["GenPart_pdgId"]))[gpos]
            gstat = ak.to_numpy(ak.flatten(ch["GenPart_status"]))[gpos]
            gpt = ak.to_numpy(ak.flatten(ch["GenPart_pt"]))[gpos]
            geta = ak.to_numpy(ak.flatten(ch["GenPart_eta"]))[gpos]
            gphi = ak.to_numpy(ak.flatten(ch["GenPart_phi"]))[gpos]
            rpt = ak.to_numpy(ak.flatten(ch["Muon_pt"]))
            reta = ak.to_numpy(ak.flatten(ch["Muon_eta"]))
            rphi = ak.to_numpy(ak.flatten(ch["Muon_phi"]))
            rq = ak.to_numpy(ak.flatten(ch["Muon_charge"]))

            uniq, cnt = np.unique(np.stack([gstat, np.abs(gpdg)], axis=1), axis=0, return_counts=True)
            for (s, p), c in zip(uniq, cnt):
                pdg_hist[f"{int(s)}:{int(p)}"] = pdg_hist.get(f"{int(s)}:{int(p)}", 0) + int(c)

            cat = np.where(np.abs(gpdg) == 13, "mu13",
                           np.where(np.abs(gpdg) == 11, "e11", "other"))
            dphi = (rphi - gphi + np.pi) % (2 * np.pi) - np.pi
            dr = np.sqrt((reta - geta) ** 2 + dphi ** 2)
            gen_chg = -np.sign(gpdg)
            bad = np.abs(np.sign(rq) - gen_chg) > 0.1
            for c in ("mu13", "e11", "other"):
                m = cat == c
                if m.any():
                    cat_dr.setdefault(c, []).append(dr[m].astype(np.float32))
                    cat_count[c] = cat_count.get(c, 0) + int(m.sum())
                    cat_charge_bad[c] = cat_charge_bad.get(c, 0) + int(bad[m].sum())

    out = {
        "n_events_read": int(n_ev),
        "sample_events": samples[:5],
        "pdgId_status_hist": dict(sorted(pdg_hist.items(), key=lambda kv: -kv[1])[:40]),
        "by_category": {},
    }
    for c, chunks in cat_dr.items():
        v = np.concatenate(chunks)
        out["by_category"][c] = {
            "n": int(v.size),
            "charge_bad_fraction": float(cat_charge_bad[c] / cat_count[c]),
            "dR_quantiles": {str(q): float(np.quantile(v, q)) for q in (0.5, 0.9, 0.99, 0.999)},
            "fraction_dR_lt_0.05": float((v < 0.05).mean()),
            "fraction_dR_gt_0.3": float((v > 0.3).mean()),
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print("events", n_ev)
    for i, s in enumerate(samples[:3]):
        print("--- event", s["event_index"])
        print("  gen:", [(g["pdgId"], g["status"], g["pt"], g["eta"]) for g in s["gen"]])
        print("  mu :", [(m["pt"], m["eta"], m["q"], m["genPartIdx"]) for m in s["muons"]])
    print("top pdgId:status", list(out["pdgId_status_hist"].items())[:20])
    print(json.dumps(out["by_category"], ensure_ascii=False, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
