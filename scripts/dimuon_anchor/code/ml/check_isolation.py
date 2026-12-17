"""Feasibility check: can the DoubleElectron ntuple give a background-suppressed
dimuon sample via muon isolation?

WHY
---
Simulator validation is currently limited by the combinatorial background in the
DoubleMu ntuple (it has no isolation variable). `Run2012B_DoubleElectron.root`
DOES carry Muon_pfRelIso03_all, so an isolation cut could suppress the
combinatorial background by orders of magnitude and make the validation
background-negligible.

This script only answers: is there enough isolated dimuon signal to be useful,
and how much does the isolation cut suppress?

Run: python code/ml/check_isolation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"D:\otus_program_data\dimuon_anchor\data") / "Run2012B_DoubleElectron.root"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
WINDOWS = {"jpsi": (2.85, 3.35), "psi2s": (3.50, 3.88),
           "ups1s": (9.25, 9.68), "z": (80.0, 102.0)}
ISO_CUTS = (0.10, 0.20)
M_MU = 0.1056583755
MAX_EVENTS = 6_000_000


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n_ev = 0
    counts = {w: {f"iso{int(c*100):02d}": 0 for c in ISO_CUTS} | {"noiso": 0}
              for w in WINDOWS}
    counts_all = 0
    nmu_hist = np.zeros(8, dtype=np.int64)

    with uproot.open(SRC) as f:
        tree = f["Events"]
        for arr in tree.iterate(
            ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass",
             "Muon_charge", "Muon_pfRelIso03_all"],
            step_size=500_000, entry_stop=MAX_EVENTS, library="ak",
        ):
            n = np.asarray(arr["nMuon"], dtype=np.int64)
            n_ev += len(n)
            np.add.at(nmu_hist, np.clip(n, 0, 7), 1)
            ev = np.repeat(np.arange(len(n), dtype=np.int64), n)
            pt = ak.to_numpy(ak.flatten(arr["Muon_pt"], axis=1)).astype(np.float64)
            eta = ak.to_numpy(ak.flatten(arr["Muon_eta"], axis=1)).astype(np.float64)
            phi = ak.to_numpy(ak.flatten(arr["Muon_phi"], axis=1)).astype(np.float64)
            ms = ak.to_numpy(ak.flatten(arr["Muon_mass"], axis=1)).astype(np.float64)
            q = ak.to_numpy(ak.flatten(arr["Muon_charge"], axis=1)).astype(np.int64)
            iso = ak.to_numpy(ak.flatten(arr["Muon_pfRelIso03_all"], axis=1)).astype(np.float64)
            if len(pt) == 0:
                continue
            base = (pt > 3.5) & (np.abs(eta) < 2.4)
            order = np.argsort(ev[base], kind="stable")
            ev_b, pt, eta, phi, ms, q, iso = (
                x[base][order] for x in (ev, pt, eta, phi, ms, q, iso))
            px = pt * np.cos(phi); py = pt * np.sin(phi)
            pz = pt * np.sinh(eta)
            e = np.sqrt(px * px + py * py + pz * pz + ms * ms)
            starts = np.flatnonzero(np.r_[True, ev_b[1:] != ev_b[:-1]])
            cnt = np.diff(np.r_[starts, len(ev_b)])
            for c in range(2, 7):
                evs = starts[cnt == c]
                if len(evs) == 0:
                    continue
                for i in range(c):
                    for j in range(i + 1, c):
                        a = evs + i; b = evs + j
                        os_m = q[a] * q[b] < 0
                        a, b = a[os_m], b[os_m]
                        if len(a) == 0:
                            continue
                        P = np.stack([px[a] + px[b], py[a] + py[b],
                                      pz[a] + pz[b], e[a] + e[b]])
                        m = np.sqrt(np.clip(P[3] ** 2 - P[0] ** 2 - P[1] ** 2 - P[2] ** 2, 0, None))
                        counts_all += len(m)
                        for w, (lo, hi) in WINDOWS.items():
                            sel = (m >= lo) & (m <= hi)
                            if not sel.any():
                                continue
                            counts[w]["noiso"] += int(sel.sum())
                            for cut in ISO_CUTS:
                                both = sel & (iso[a] < cut) & (iso[b] < cut)
                                counts[w][f"iso{int(cut*100):02d}"] += int(both.sum())

    print(f"events scanned: {n_ev:,}")
    print("nMuon distribution (clipped at 7):")
    for k in range(8):
        if nmu_hist[k]:
            print(f"   nMuon={k} : {nmu_hist[k]:,}")
    print(f"\nall OS dimuon pairs in acceptance: {counts_all:,}")
    print(f"\n{'window':8s} {'no isolation':>14s} {'iso<0.10':>12s} {'iso<0.20':>12s} "
          f"{'suppression@0.20':>18s}")
    for w in WINDOWS:
        c = counts[w]
        s = c["noiso"] / max(c["iso20"], 1)
        print(f"{w:8s} {c['noiso']:>14,} {c['iso10']:>12,} {c['iso20']:>12,} "
              f"{s:>18.2f}")
    out = {"source": SRC.name, "events_scanned": int(n_ev),
           "counts": counts, "all_os_pairs": int(counts_all),
           "nmuon_hist": nmu_hist.tolist()}
    (OUT / "isolation_feasibility.json").write_text(json.dumps(out, indent=1),
                                                    encoding="utf-8")
    print(f"\nwrote {OUT/'isolation_feasibility.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
