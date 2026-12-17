# -*- coding: utf-8 -*-
"""Dimuon pairs with the muons' impact parameters, from the two open-data files (probe; CPU; data only).

Label: probe, sandbox; my check (Fable).  A data product for dc_origin.py; nothing here is a result.

Why.  The pair files of this project (D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1) carry no impact parameters.  The
two reduced files of CMS open-data records 12365 and 12366 (Run2012B and Run2012C DoubleMuParked; 26,084,708 +
35,455,705 = 61,540,413 events, the number of events the pair files were made from) carry Muon_dxy, Muon_dxyErr,
Muon_dz, Muon_dzErr.  dc_origin.py needs them to test whether the mass split between the two charge orderings in phi
(probes/2026-12-03_network_step2_data/nd_ordering.py) is made by displaced decays.

Selection at this stage (loose on purpose; dc_origin.py applies the rest):
    exactly two muons in the event, opposite charge, both pT > 3.5 GeV, both |eta| < 2.4,
    mass in one of   charm [2.60, 4.10)   upsilon [8.50, 11.50)   z [60, 120)   GeV.
Mass: from (pT, eta, phi) of the two muons as stored (float32 promoted to float64), dc_common.mass.
Stored per pair: m, pt1, eta1, phi1, pt2, eta2, phi2 (muon order as in the file), q1 (charge of the first muon; the
second is the opposite), dxy1, dxy2, dxyErr1, dxyErr2, dz1, dz2, dzErr1, dzErr2, run, entry (index of the event in its
file).  Nothing is cut on the impact parameters here.
Output: D:/otus_program_data/dimuon_dxy_v1/<range>_<B|C>.npz, and dc_extract.json (counts) next to this script.
usage: python -B dc_extract.py        (DC_SMOKE=1: the first 2,000,000 events of file B only, output to ..._smoke)
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import awkward as ak
import numpy as np
import uproot

from dc_common import mass

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.environ.get("DC_SMOKE", "") == "1"
FILES = (("B", "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root"), ("C", "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"))
OUT = "D:/otus_program_data/dimuon_dxy_v1" + ("_smoke" if SMOKE else "")
RANGES = {"charm": (2.60, 4.10), "upsilon": (8.50, 11.50), "z": (60.0, 120.0)}
STEP = 1_000_000
PER_MUON = ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dxyErr", "Muon_dz", "Muon_dzErr")
KEYS = ("m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "dz1", "dz2", "dzErr1", "dzErr2", "run", "entry")


def main():
    os.makedirs(OUT, exist_ok=True)
    ex = ThreadPoolExecutor(8)
    man = {"label": "probe, sandbox; data product", "smoke": SMOKE, "ranges_GeV": RANGES, "output": OUT, "files": {}}
    for tag, path in FILES:
        if SMOKE and tag != "B":
            continue
        t0 = time.time()
        tree = uproot.open(path)["Events"]
        n = int(tree.num_entries)
        stop = min(n, 2_000_000) if SMOKE else n
        acc = {r: {k: [] for k in KEYS} for r in RANGES}
        seen = {"events": 0, "two_muons": 0, "opposite_sign_in_acceptance": 0}
        for b, rep in tree.iterate(["run", "nMuon"] + list(PER_MUON), step_size=STEP, entry_stop=stop, library="ak", report=True,
                                   decompression_executor=ex, interpretation_executor=ex):
            cnt = ak.to_numpy(b["nMuon"]).astype(np.int64)
            off = np.cumsum(cnt) - cnt
            two = cnt == 2
            i0 = off[two]
            v = {}
            for name in PER_MUON:
                flat = ak.to_numpy(ak.flatten(b[name]))
                assert flat.size == int(cnt.sum()), "nMuon does not match the length of %s" % name
                v[name] = (flat[i0], flat[i0 + 1])
            run = ak.to_numpy(b["run"])[two]
            entry = int(rep.tree_entry_start) + np.nonzero(two)[0].astype(np.int64)
            q1, q2 = v["Muon_charge"]
            pt1, pt2 = v["Muon_pt"][0].astype(np.float64), v["Muon_pt"][1].astype(np.float64)
            e1, e2 = v["Muon_eta"][0].astype(np.float64), v["Muon_eta"][1].astype(np.float64)
            f1, f2 = v["Muon_phi"][0].astype(np.float64), v["Muon_phi"][1].astype(np.float64)
            keep = (q1.astype(np.int64) * q2.astype(np.int64) < 0) & (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
            m = mass(pt1, e1, f1, pt2, e2, f2)
            seen["events"] += int(cnt.size)
            seen["two_muons"] += int(two.sum())
            seen["opposite_sign_in_acceptance"] += int(keep.sum())
            for r, (lo, hi) in RANGES.items():
                s = keep & (m >= lo) & (m < hi)
                a = acc[r]
                a["m"].append(m[s])
                for k, src in (("pt1", v["Muon_pt"][0]), ("eta1", v["Muon_eta"][0]), ("phi1", v["Muon_phi"][0]), ("pt2", v["Muon_pt"][1]), ("eta2", v["Muon_eta"][1]),
                               ("phi2", v["Muon_phi"][1]), ("dxy1", v["Muon_dxy"][0]), ("dxy2", v["Muon_dxy"][1]), ("dxyErr1", v["Muon_dxyErr"][0]),
                               ("dxyErr2", v["Muon_dxyErr"][1]), ("dz1", v["Muon_dz"][0]), ("dz2", v["Muon_dz"][1]), ("dzErr1", v["Muon_dzErr"][0]), ("dzErr2", v["Muon_dzErr"][1])):
                    a[k].append(src[s].astype(np.float32))
                a["q1"].append(q1[s].astype(np.int8))
                a["run"].append(run[s].astype(np.int32))
                a["entry"].append(entry[s])
            print("  %s: %d / %d events, %.0f s" % (tag, seen["events"], stop, time.time() - t0), flush=True)
        info = dict(seen, entries_in_file=n, entries_read=stop, seconds=time.time() - t0, pairs={})
        for r in RANGES:
            arrs = {k: np.concatenate(a) for k, a in acc[r].items()}
            np.savez(os.path.join(OUT, "%s_%s.npz" % (r, tag)), **arrs)
            info["pairs"][r] = int(arrs["m"].size)
        man["files"][tag] = info
        print("%s: %s" % (tag, json.dumps(info)), flush=True)
    json.dump(man, open(os.path.join(HERE, "dc_extract%s.json" % ("_smoke" if SMOKE else "")), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
