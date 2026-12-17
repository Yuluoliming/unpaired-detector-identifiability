"""Fast QA gate: can we see resonance peaks in the DoubleMu file?

Streams a bounded number of events, forms opposite-sign dimuon pairs,
and accumulates a coarse dimuon invariant-mass spectrum.
Read-only w.r.t. source data.
"""
from __future__ import annotations

import argparse

import numpy as np
import awkward as ak
import uproot

from otus_core.paths import NANOAOD
M_MU = 0.1056583755


def four_vec(pt, eta, phi, mass):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    e = np.sqrt(px * px + py * py + pz * pz + mass * mass)
    return px, py, pz, e


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-events", type=int, default=3_000_000)
    ap.add_argument("--chunk", type=int, default=500_000)
    args = ap.parse_args()

    if not NANOAOD.is_file():
        ap.error("raw NanoAOD not found at %s; set DIMUON_ANCHOR_NANOAOD" % NANOAOD)

    edges = np.concatenate([np.arange(0.0, 12.0, 0.02), np.arange(12.0, 160.0, 0.5)])
    h = np.zeros(len(edges) - 1, dtype=np.int64)
    n_ev = 0
    n_pair = 0
    nmu_hist = np.zeros(12, dtype=np.int64)

    with uproot.open(NANOAOD) as f:
        tree = f["Events"]
        for arr in tree.iterate(
            ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"],
            step_size=args.chunk,
            entry_stop=args.max_events,
            library="ak",
        ):
            n = np.asarray(arr["nMuon"], dtype=np.int64)
            n_ev += len(n)
            np.add.at(nmu_hist, np.clip(n, 0, 11), 1)
            # expand to per-muon, with event index
            ev_idx = np.repeat(np.arange(len(n)), n)
            pt = ak.to_numpy(ak.flatten(arr["Muon_pt"], axis=1)).astype(np.float64)
            eta = ak.to_numpy(ak.flatten(arr["Muon_eta"], axis=1)).astype(np.float64)
            phi = ak.to_numpy(ak.flatten(arr["Muon_phi"], axis=1)).astype(np.float64)
            ms = ak.to_numpy(ak.flatten(arr["Muon_mass"], axis=1)).astype(np.float64)
            q = ak.to_numpy(ak.flatten(arr["Muon_charge"], axis=1)).astype(np.int64)
            if len(pt) == 0:
                continue
            # standard-ish acceptance for 2012 dimuon: pT>4, |eta|<2.4
            sel = (pt > 4.0) & (np.abs(eta) < 2.4)
            ev_idx, pt, eta, phi, ms, q = ev_idx[sel], pt[sel], eta[sel], phi[sel], ms[sel], q[sel]
            px, py, pz, e = four_vec(pt, eta, phi, ms)
            # pair within same event via sorted grouping
            order = np.argsort(ev_idx, kind="stable")
            ev_idx, px, py, pz, e, q = (x[order] for x in (ev_idx, px, py, pz, e, q))
            starts = np.flatnonzero(np.r_[True, ev_idx[1:] != ev_idx[:-1]])
            counts = np.diff(np.r_[starts, len(ev_idx)])
            for c in range(2, 7):
                evs = starts[counts == c]
                if len(evs) == 0:
                    continue
                for i in range(c):
                    for j in range(i + 1, c):
                        a = evs + i
                        b = evs + j
                        os_mask = q[a] * q[b] < 0
                        a, b = a[os_mask], b[os_mask]
                        if len(a) == 0:
                            continue
                        ptot = np.stack([px[a] + px[b], py[a] + py[b], pz[a] + pz[b], e[a] + e[b]])
                        m2 = ptot[3] ** 2 - ptot[0] ** 2 - ptot[1] ** 2 - ptot[2] ** 2
                        m = np.sqrt(np.clip(m2, 1e-6, None))
                        h += np.histogram(m, bins=edges)[0]
                        n_pair += len(m)

    print(f"events scanned : {n_ev:,}")
    print(f"OS dimuon pairs: {n_pair:,}")
    print("nMuon distribution (clipped at 11):")
    for k in range(12):
        if nmu_hist[k]:
            print(f"   nMuon={k:2d} : {nmu_hist[k]:,}")
    print("\nTop 40 mass regions by occupancy (0.02 GeV bins < 12 GeV, else 0.5 GeV):")
    idx = np.argsort(h)[::-1][:12]
    for i in sorted(idx):
        print(f"   m in [{edges[i]:7.2f},{edges[i+1]:7.2f}) : {h[i]:>10,}")
    # window counts
    for name, lo, hi in [("Jpsi", 2.8, 3.4), ("psi2S", 3.4, 3.9), ("Ups1S", 9.0, 9.8), ("Z", 86.0, 96.0)]:
        c = h[(edges[:-1] >= lo) & (edges[1:] <= hi)].sum()
        print(f"   window {name:6s} [{lo},{hi}) : {c:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
