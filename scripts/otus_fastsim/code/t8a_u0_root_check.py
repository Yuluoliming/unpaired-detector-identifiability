# -*- coding: utf-8 -*-
"""T8a U0.5: confirm the 12353 DY sample is readable and yields gen-reco matched
muon pairs inside a single event (needed by the C-Z closure of U6).

Run with py -3.10 (uproot + awkward available).  Read-only on the sample.
Writes verify/T8a/U0_root_12353.json.
"""
import json
import os
import sys
import time

import awkward as ak
import numpy as np
import uproot

ROOT = r"D:\cms_opendata\12353\DYJetsToLL.root"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U0_root_12353.json"

PT_MIN = 3.5
ETA_MAX = 2.4
DR_MAX = 0.01
DXY_MAX = 0.05

MUON_BRANCHES = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge",
                 "Muon_dxy", "Muon_genPartIdx"]
GEN_BRANCHES = ["GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId"]
EVENT_BRANCHES = ["run", "luminosityBlock", "event", "nMuon", "nGenPart"]

MAX_EVENTS = 1_000_000
BATCH = 200_000


def main():
    t0 = time.time()
    counts = dict(n_events=0, n_muon=0, n_muon_sel=0, n_muon_gen=0, n_muon_bprime=0,
                  n_events_two_bprime=0, n_events_two_bprime_os=0,
                  n_val_events=0, n_val_two_bprime_os=0)
    run_ranges = []
    with uproot.open(ROOT) as f:
        tree = f["Events"]
        n_total = int(tree.num_entries)
        for lo in range(0, min(n_total, MAX_EVENTS), BATCH):
            hi = min(lo + BATCH, n_total)
            arr = tree.arrays(EVENT_BRANCHES + MUON_BRANCHES + GEN_BRANCHES,
                              entry_start=lo, entry_stop=hi, library="ak")
            n_ev = len(arr)
            counts["n_events"] += n_ev
            if lo == 0:
                run_ranges.append((int(arr["run"][0]), int(arr["run"][-1])))
            mu_pt = arr["Muon_pt"]
            mu_eta = arr["Muon_eta"]
            mu_phi = arr["Muon_phi"]
            mu_dxy = arr["Muon_dxy"]
            mu_gi = arr["Muon_genPartIdx"]
            mu_q = arr["Muon_charge"]
            gp_eta = arr["GenPart_eta"]
            gp_phi = arr["GenPart_phi"]
            gp_pdg = arr["GenPart_pdgId"]

            n_mu = ak.num(mu_pt)
            counts["n_muon"] += int(ak.sum(n_mu))
            sel = (mu_pt > PT_MIN) & (np.abs(mu_eta) < ETA_MAX)
            counts["n_muon_sel"] += int(ak.sum(sel))
            gsel = sel & (mu_gi >= 0) & (mu_gi < ak.num(gp_pdg))
            counts["n_muon_gen"] += int(ak.sum(gsel))
            # gather the matched gen muon by positional index
            gi = ak.where(gsel, mu_gi, 0)
            g_eta = gp_eta[gi]
            g_phi = gp_phi[gi]
            g_id = np.abs(gp_pdg[gi])
            dr = np.hypot(mu_eta - g_eta, (mu_phi - g_phi + np.pi) % (2 * np.pi) - np.pi)
            bprime = gsel & (g_id == 13) & (dr < DR_MAX) & (np.abs(mu_dxy) < DXY_MAX)
            counts["n_muon_bprime"] += int(ak.sum(bprime))
            n_bp = ak.sum(bprime, axis=1)
            two = n_bp >= 2
            counts["n_events_two_bprime"] += int(ak.sum(two))
            # at least one opposite-sign pair among the B' muons of the event
            q_bp = ak.where(bprime, mu_q, 0)
            has_pos = ak.sum(q_bp == 1, axis=1) >= 1
            has_neg = ak.sum(q_bp == -1, axis=1) >= 1
            two_os = two & has_pos & has_neg
            counts["n_events_two_bprime_os"] += int(ak.sum(two_os))
            evt = arr["event"]
            is_val = (evt % 10) == 1
            counts["n_val_events"] += int(ak.sum(is_val))
            counts["n_val_two_bprime_os"] += int(ak.sum(two_os & is_val))


    payload = {
        "task": "T8a U0.5",
        "source": ROOT,
        "source_size_bytes": os.path.getsize(ROOT),
        "entries_total": n_total,
        "events_read": counts["n_events"],
        "read_fraction": counts["n_events"] / n_total,
        "selection": {
            "muon_pt_min": PT_MIN, "muon_abs_eta_max": ETA_MAX,
            "dr_reco_gen_max": DR_MAX, "abs_dxy_max": DXY_MAX,
            "matching": "Muon_genPartIdx -> GenPart, |pdgId| == 13, dR(Muon, GenPart) < 0.01",
            "note": "this is caliber Bprime of caliber.py, re-derived here from the source branches",
        },
        "counts": counts,
        "run_range_first_batch": run_ranges,
        "wall_s": round(time.time() - t0, 1),
        "readable": True,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print(json.dumps(payload["counts"], indent=1, ensure_ascii=False))
    print("wall_s", payload["wall_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
