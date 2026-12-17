# -*- coding: utf-8 -*-
"""S1: extra set X (events with nMuon >= 3 and exactly two good muons) and known answer KE1 (probe; CPU; data only).
good muon: pT > 3.5, |eta| < 2.4, charge != 0, stored impact parameter (gt_common.muon_has_ip).
Masses: charm and upsilon ranges with dc_common.mass (as dc_extract.py / ni_extract_ss.py / uo_data.py), z range with the
zw_extract.py mass (explicit muon-mass formula), so that M-type pairs would get bit-identical masses.
usage: python -B ev_extract.py <B|C> [smoke]
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import awkward as ak
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_global_track_rule"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_z_wing_global_tracks"))
from dc_common import mass as mass_dc  # noqa: E402
import gt_common as G  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
FILES = {"B": "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root", "C": "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"}
RANGES = {"charm": (2.60, 4.10), "upsilon": (8.50, 11.50), "z": (60.0, 120.0)}
M_MU = 0.1056583745
PER_MUON = ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dxyErr")


def mass_zw(pt1, e1, f1, pt2, e2, f2):   # verbatim formula of zw_extract.mass
    E1 = np.sqrt(pt1 * pt1 * np.cosh(e1) ** 2 + M_MU * M_MU)
    E2 = np.sqrt(pt2 * pt2 * np.cosh(e2) ** 2 + M_MU * M_MU)
    return np.sqrt(np.clip(2 * M_MU * M_MU + 2 * (E1 * E2 - pt1 * pt2 * (np.cos(f1 - f2) + np.sinh(e1) * np.sinh(e2))), 0, None))


def main():
    tag = sys.argv[1]
    smoke = len(sys.argv) > 2 and sys.argv[2] == "smoke"
    out = "D:/otus_program_data/probe_cache/event_selection_2026-12-10" + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    ex = ThreadPoolExecutor(8)
    tree = uproot.open(FILES[tag])["Events"]
    n = int(tree.num_entries)
    stop = min(n, 2_000_000) if smoke else n
    acc = {r: {} for r in RANGES}
    add = lambda r, k, v: acc[r].setdefault(k, []).append(v)
    ke1 = {r: 0 for r in RANGES}
    seen = {"events": 0, "events_nMuon_ge3": 0, "events_X": 0, "events_nMuon2": 0}
    xpairs = {r: {"os": 0, "ss": 0} for r in RANGES}
    for b, rep in tree.iterate(["run", "nMuon"] + list(PER_MUON), step_size=1_000_000, entry_stop=stop, library="ak", report=True,
                               decompression_executor=ex, interpretation_executor=ex):
        cnt = ak.to_numpy(b["nMuon"]).astype(np.int64)
        nev = cnt.size
        tot = int(cnt.sum())
        flat = {}
        for name in PER_MUON:
            f = ak.to_numpy(ak.flatten(b[name]))
            assert f.size == tot
            flat[name] = f
        run = ak.to_numpy(b["run"])
        start = int(rep.tree_entry_start)
        off = np.cumsum(cnt) - cnt
        # ---- KE1: nMuon == 2, opposite sign, acceptance only (dc_extract.py)
        two = cnt == 2
        i0 = off[two]
        pt1, pt2 = flat["Muon_pt"][i0].astype(np.float64), flat["Muon_pt"][i0 + 1].astype(np.float64)
        e1, e2 = flat["Muon_eta"][i0].astype(np.float64), flat["Muon_eta"][i0 + 1].astype(np.float64)
        f1, f2 = flat["Muon_phi"][i0].astype(np.float64), flat["Muon_phi"][i0 + 1].astype(np.float64)
        q1, q2 = flat["Muon_charge"][i0], flat["Muon_charge"][i0 + 1]
        keep = (q1.astype(np.int64) * q2.astype(np.int64) < 0) & (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
        m = mass_dc(pt1, e1, f1, pt2, e2, f2)
        for r, (lo, hi) in RANGES.items():
            ke1[r] += int((keep & (m >= lo) & (m < hi)).sum())
        # ---- X
        ev_id = np.repeat(np.arange(nev), cnt)
        pt, eta, q = flat["Muon_pt"].astype(np.float64), flat["Muon_eta"].astype(np.float64), flat["Muon_charge"]
        good = (pt > 3.5) & (np.abs(eta) < 2.4) & (q != 0) & G.muon_has_ip(flat["Muon_dxy"], flat["Muon_dxyErr"])
        ngood = np.bincount(ev_id[good], minlength=nev)
        isX = (cnt >= 3) & (ngood == 2)
        idx = np.nonzero(good)[0]
        idx = idx[isX[ev_id[idx]]]
        i1, i2 = idx[0::2], idx[1::2]
        assert i1.size == int(isX.sum()) and np.all(ev_id[i1] == ev_id[i2])
        ev = ev_id[i1]
        seen["events"] += nev
        seen["events_nMuon_ge3"] += int((cnt >= 3).sum())
        seen["events_nMuon2"] += int(two.sum())
        seen["events_X"] += int(isX.sum())
        P = {k: (flat[k][i1], flat[k][i2]) for k in PER_MUON}
        p1, p2 = P["Muon_pt"][0].astype(np.float64), P["Muon_pt"][1].astype(np.float64)
        a1, a2 = P["Muon_eta"][0].astype(np.float64), P["Muon_eta"][1].astype(np.float64)
        c1, c2 = P["Muon_phi"][0].astype(np.float64), P["Muon_phi"][1].astype(np.float64)
        qq = P["Muon_charge"][0].astype(np.int64) * P["Muon_charge"][1].astype(np.int64)
        for r, (lo, hi) in RANGES.items():
            mm = mass_zw(p1, a1, c1, p2, a2, c2) if r == "z" else mass_dc(p1, a1, c1, p2, a2, c2)
            s = (mm >= lo) & (mm < hi)
            add(r, "m", mm[s])
            add(r, "os", (qq < 0)[s])
            for k, nm in (("Muon_pt", "pt"), ("Muon_eta", "eta"), ("Muon_phi", "phi"), ("Muon_dxy", "dxy"), ("Muon_dxyErr", "dxyErr")):
                add(r, nm + "1", P[k][0][s].astype(np.float32))
                add(r, nm + "2", P[k][1][s].astype(np.float32))
            add(r, "q1", P["Muon_charge"][0][s].astype(np.int8))
            add(r, "q2", P["Muon_charge"][1][s].astype(np.int8))
            add(r, "run", run[ev][s].astype(np.int32))
            add(r, "entry", (start + ev)[s].astype(np.int64))
            add(r, "nMuon", cnt[ev][s].astype(np.int16))
            xpairs[r]["os"] += int((s & (qq < 0)).sum())
            xpairs[r]["ss"] += int((s & (qq > 0)).sum())
        print("  %s: %d / %d events, X events %d, %.0f s" % (tag, seen["events"], stop, seen["events_X"], time.time() - t0), flush=True)
    for r in RANGES:
        arrs = {k: np.concatenate(a) for k, a in acc[r].items()}
        np.savez(os.path.join(out, "X_%s_%s.npz" % (r, tag)), **arrs)
    info = dict(seen, tag=tag, smoke=smoke, entries_in_file=n, entries_read=stop, KE1_pairs=ke1, X_pairs=xpairs, seconds=time.time() - t0)
    json.dump(info, open(os.path.join(out, "ev_extract_%s.json" % tag), "w", encoding="utf-8"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
