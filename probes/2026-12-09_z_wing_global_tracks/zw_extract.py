# -*- coding: utf-8 -*-
"""Reduce one open-data file to its dimuon pairs between 60 and 120 GeV, opposite AND same sign (probe; CPU).

Label: probe, sandbox; data product of this probe, my implementation (Fable), no second implementation.
Why a new extraction: D:/otus_program_data/dimuon_dxy_v1 holds only the opposite-sign Z pairs and no missing
transverse momentum; zw_global.py could therefore restrict the opposite-sign pairs to two global tracks but not the
same-sign template.  This one keeps both signs and adds what the files offer for telling the kinds of pairs apart.

Selection (the project's, as dc_extract.py): exactly two muons in the event (nMuon == 2), both pT > 3.5 GeV and
|eta| < 2.4, both charges non-zero, 60 <= m < 120 GeV, m from the two muons with the muon mass 0.1056583745.
Stored per pair: m (float64), os (opposite sign), and per muon (order as in the file) pt, eta, phi, q, dxy, dxyErr,
dz, iso (pfRelIso04_all) and, where the file has them, tightId and softId; per event MET_pt, MET_phi, PV_npvs, run,
entry (index of the event in its file) and, where the file has them, the three trigger bits.
In these files Muon_dxy is -999 when the muon has no global track (AOD2NanoAOD.cc of the open-data production).

usage: python -B zw_extract.py <name> <root path> [smoke]
       -> D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_<name>.npz and pairs_<name>.json next to it
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import awkward as ak  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402

OUT = "D:/otus_program_data/probe_cache/z_wing_2026-12-09"
M_MU = 0.1056583745
HLT = ("HLT_IsoMu24_eta2p1", "HLT_IsoMu24", "HLT_IsoMu17_eta2p1_LooseIsoPFTau20")
PER_MUON = [("Muon_pt", "pt", np.float32), ("Muon_eta", "eta", np.float32), ("Muon_phi", "phi", np.float32), ("Muon_charge", "q", np.int8),
            ("Muon_dxy", "dxy", np.float32), ("Muon_dxyErr", "dxyErr", np.float32), ("Muon_dz", "dz", np.float32),
            ("Muon_pfRelIso04_all", "iso", np.float32)]
OPTIONAL = [("Muon_tightId", "tight", np.int8), ("Muon_softId", "soft", np.int8), ("Muon_genPartIdx", "gen", np.int32)]
PER_EVENT = [("MET_pt", "met", np.float32), ("MET_phi", "met_phi", np.float32), ("PV_npvs", "npvs", np.int32), ("run", "run", np.int32)]


def mass(pt1, e1, f1, pt2, e2, f2):
    E1 = np.sqrt(pt1 * pt1 * np.cosh(e1) ** 2 + M_MU * M_MU)
    E2 = np.sqrt(pt2 * pt2 * np.cosh(e2) ** 2 + M_MU * M_MU)
    return np.sqrt(np.clip(2 * M_MU * M_MU + 2 * (E1 * E2 - pt1 * pt2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))), 0, None))


def main():
    name, path = sys.argv[1], sys.argv[2]
    smoke = len(sys.argv) > 3 and sys.argv[3] == "smoke"
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tree = uproot.open(path)["Events"]
    keys = set(tree.keys())
    per_muon = PER_MUON + [x for x in OPTIONAL if x[0] in keys]
    per_event = [x for x in PER_EVENT if x[0] in keys]
    hlt = [h for h in HLT if h in keys]
    n = int(tree.num_entries)
    stop = min(n, 500_000) if smoke else n
    acc = {}
    add = lambda k, v: acc.setdefault(k, []).append(v)
    seen = {"events": 0, "two_muons": 0, "in_acceptance": 0, "opposite_sign_60_120": 0, "same_sign_60_120": 0}
    ex = ThreadPoolExecutor(8)
    br = ["nMuon"] + [b for b, _, _ in per_muon] + [b for b, _, _ in per_event] + hlt
    for b, rep in tree.iterate(br, step_size=1_000_000, entry_stop=stop, library="ak", report=True, decompression_executor=ex, interpretation_executor=ex):
        cnt = ak.to_numpy(b["nMuon"]).astype(np.int64)
        off = np.cumsum(cnt) - cnt
        two = cnt == 2
        i0 = off[two]
        v = {}
        for bn, k, _ in per_muon:
            flat = ak.to_numpy(ak.flatten(b[bn]))
            assert flat.size == int(cnt.sum()), "nMuon does not match the length of %s" % bn
            v[k] = (flat[i0], flat[i0 + 1])
        pt1, pt2 = v["pt"][0].astype(np.float64), v["pt"][1].astype(np.float64)
        e1, e2 = v["eta"][0].astype(np.float64), v["eta"][1].astype(np.float64)
        f1, f2 = v["phi"][0].astype(np.float64), v["phi"][1].astype(np.float64)
        qq = v["q"][0].astype(np.int64) * v["q"][1].astype(np.int64)
        acc_ok = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4) & (qq != 0)
        m = mass(pt1, e1, f1, pt2, e2, f2)
        s = acc_ok & (m >= 60.0) & (m < 120.0)
        seen["events"] += int(cnt.size)
        seen["two_muons"] += int(two.sum())
        seen["in_acceptance"] += int(acc_ok.sum())
        seen["opposite_sign_60_120"] += int((s & (qq < 0)).sum())
        seen["same_sign_60_120"] += int((s & (qq > 0)).sum())
        add("m", m[s])
        add("os", (qq < 0)[s])
        for _, k, dt in per_muon:
            add(k + "1", v[k][0][s].astype(dt))
            add(k + "2", v[k][1][s].astype(dt))
        for bn, k, dt in per_event:
            add(k, ak.to_numpy(b[bn])[two][s].astype(dt))
        for h in hlt:
            add(h, ak.to_numpy(b[h])[two][s].astype(np.int8))
        add("entry", (int(rep.tree_entry_start) + np.nonzero(two)[0].astype(np.int64))[s])
        print("  %s: %d / %d events, %.0f s" % (name, seen["events"], stop, time.time() - t0), flush=True)
    arrs = {k: np.concatenate(a) for k, a in acc.items()}
    tag = name + ("_smoke" if smoke else "")
    np.savez(os.path.join(OUT, "pairs_%s.npz" % tag), **arrs)
    info = dict(seen, name=name, path=path, entries_in_file=n, entries_read=stop, seconds=time.time() - t0, columns=sorted(arrs.keys()),
                label="probe, sandbox; data product")
    json.dump(info, open(os.path.join(OUT, "pairs_%s.json" % tag), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "columns"}), flush=True)


if __name__ == "__main__":
    main()
