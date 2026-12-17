# -*- coding: utf-8 -*-
"""Same-sign dimuon pairs of the charmonium range with the muons' impact parameters (probe; CPU; data only).

Label: probe; my check (Fable).  A data product for ni_data.py; nothing here is a result.

Why.  Ziqing 2026-12-03: for the J/psi and the psi(2S) each muon's phi is moved to the decay point and the pairs that
cannot be moved are dropped; "cannot be moved" = at least one muon has no global track, i.e. no stored impact
parameter (ds_rule.py).  The fits of the mass spectrum take the shape of the background from the same-sign pairs.
For that template to stand for the opposite-sign background THAT IS LEFT after the drop, the same track requirement
has to be put on the same-sign pairs.  The same-sign pair files of the project (dimuon_pairs_ss_v1) carry no impact
parameters, and D:/otus_program_data/dimuon_dxy_v1 holds opposite-sign pairs only (dc_extract.py).

This script is dc_extract.py with the sign condition reversed and the charmonium range only:
    exactly two muons in the event, SAME charge, both pT > 3.5 GeV, both |eta| < 2.4, mass in [2.60, 4.10) GeV.
Stored per pair: m, pt1, eta1, phi1, pt2, eta2, phi2 (muon order as in the file), q1 (the common charge), dxy1,
dxy2, dxyErr1, dxyErr2, run, entry.  Nothing is cut on the impact parameters here.
Output: D:/otus_program_data/dimuon_dxy_v1_ss/charm_<B|C>.npz, and ni_extract_ss.json (counts) next to this script.

Known answer (written before the run): KX1, in ni_data.py -- the same-sign pairs of the J/psi window (2.95 to 3.25 GeV,
steps, the eight cells) number exactly what ho_data_count.json holds for dimuon_pairs_ss_v1 ("Jpsi_window_SS").
usage: python -B ni_extract_ss.py        (NI_SMOKE=1: the first 2,000,000 events of file B only, output to ..._smoke)
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import awkward as ak
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-12-03_displaced_charmonium"))
from dc_common import mass  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SMOKE = os.environ.get("NI_SMOKE", "") == "1"
FILES = (("B", "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root"), ("C", "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"))
OUT = "D:/otus_program_data/dimuon_dxy_v1_ss" + ("_smoke" if SMOKE else "")
LO, HI = 2.60, 4.10
STEP = 1_000_000
PER_MUON = ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dxyErr")
KEYS = ("m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "run", "entry")


def main():
    os.makedirs(OUT, exist_ok=True)
    ex = ThreadPoolExecutor(8)
    man = {"label": "probe; data product", "smoke": SMOKE, "range_GeV": [LO, HI], "output": OUT, "files": {}}
    for tag, path in FILES:
        if SMOKE and tag != "B":
            continue
        t0 = time.time()
        tree = uproot.open(path)["Events"]
        n = int(tree.num_entries)
        stop = min(n, 2_000_000) if SMOKE else n
        acc = {k: [] for k in KEYS}
        seen = {"events": 0, "two_muons": 0, "same_sign_in_acceptance": 0}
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
            keep = (q1.astype(np.int64) * q2.astype(np.int64) > 0) & (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
            m = mass(pt1, e1, f1, pt2, e2, f2)
            seen["events"] += int(cnt.size)
            seen["two_muons"] += int(two.sum())
            seen["same_sign_in_acceptance"] += int(keep.sum())
            s = keep & (m >= LO) & (m < HI)
            acc["m"].append(m[s])
            for k, src in (("pt1", v["Muon_pt"][0]), ("eta1", v["Muon_eta"][0]), ("phi1", v["Muon_phi"][0]), ("pt2", v["Muon_pt"][1]), ("eta2", v["Muon_eta"][1]),
                           ("phi2", v["Muon_phi"][1]), ("dxy1", v["Muon_dxy"][0]), ("dxy2", v["Muon_dxy"][1]), ("dxyErr1", v["Muon_dxyErr"][0]), ("dxyErr2", v["Muon_dxyErr"][1])):
                acc[k].append(src[s].astype(np.float32))
            acc["q1"].append(q1[s].astype(np.int8))
            acc["run"].append(run[s].astype(np.int32))
            acc["entry"].append(entry[s])
        arrs = {k: np.concatenate(a) for k, a in acc.items()}
        np.savez(os.path.join(OUT, "charm_%s.npz" % tag), **arrs)
        info = dict(seen, entries_in_file=n, entries_read=stop, seconds=time.time() - t0, pairs=int(arrs["m"].size))
        man["files"][tag] = info
        print("%s: %s" % (tag, json.dumps(info)), flush=True)
    json.dump(man, open(os.path.join(HERE, "ni_extract_ss%s.json" % ("_smoke" if SMOKE else "")), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
