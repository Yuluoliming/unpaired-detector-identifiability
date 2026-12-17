# -*- coding: utf-8 -*-
"""Kit of HDREV1 (NOT part of the payload): builds reference_index.json and reference_counts.json from the stored arrays.

Label: probe; written by the Sonnet 5.5 sub-agent from the existing code, no second implementation.
reference_counts.json = the counts of the existing outputs in the layout the SPEC asks for (A_counts.json, H_counts.json):
  A_counts: events / two_muons / in_acceptance from probe_cache/z_wing_2026-12-09/pairs_dm<B|C>.json (written by the Z extraction that
  makes the A tables' z), rows = the number of rows of the stored tables;
  H_counts: recomputed here from the stored tables with the existing decay_point (dc_origin.py) and cell grid (otus_fastsim.anchors.cells).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
from dc_origin import decay_point  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

DXY = "D:/otus_program_data/dimuon_dxy_v1"
SS = "D:/otus_program_data/dimuon_dxy_v1_ss"
UPSS = "D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08"
ZW = "D:/otus_program_data/probe_cache/z_wing_2026-12-09"
NI = os.path.join(PROBES, "2026-12-04_network_interpolation", "ni_data.npz")
GI = os.path.join(PROBES, "2026-12-09_global_track_rule", "interp", "gi_data.npz")
REF_TABLE = {"z": ZW + "/pairs_dm%s.npz", "charm_os": DXY + "/charm_%s.npz", "charm_ss": SS + "/charm_%s.npz",
             "ups_os": DXY + "/upsilon_%s.npz", "ups_ss": UPSS + "/ups_ss_%s.npz"}
COLS = ["m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "run", "entry"]
ONIA = (2, 3, 7, 8, 12, 13, 17, 18)


def main():
    idx = []
    for tag in ("B", "C"):
        for stem, pat in REF_TABLE.items():
            cols = COLS + (["os"] if stem == "z" else [])
            idx.append({"output": "A_%s_%s.npz" % (stem, tag), "reference": pat % tag, "kind": "table", "key": "entry", "arrays": cols})
    charm = [k for k in np.load(NI).files if k.startswith(("Jpsi_", "psi2S_"))]
    gi = [k for k in np.load(GI).files]
    idx.append({"output": "C_charm.npz", "reference": NI, "kind": "hist", "arrays": [[k, k] for k in sorted(charm)]})
    idx.append({"output": "D_ups_z.npz", "reference": GI, "kind": "hist", "arrays": [[k, k] for k in sorted(gi)]})
    # informational: the Upsilon and Z arrays of ni_data.npz are copies of an older file (other pair files, mass different in the ninth digit)
    idx.append({"output": "D_ups_z.npz", "reference": NI, "kind": "hist", "cross": True,
                "arrays": [["Ups_os_all", "Ups_os"], ["Ups_ss_all", "Ups_ss"], ["Z_os_all", "Z_os"], ["Z_ss_all", "Z_ss"]]})
    idx.append({"output": "A_counts.json", "kind": "json"})
    idx.append({"output": "H_counts.json", "kind": "json"})
    json.dump(idx, open(os.path.join(HERE, "reference_index.json"), "w", encoding="utf-8"), indent=1)
    counts = {"A_counts.json": {}, "H_counts.json": {}}
    for tag in ("B", "C"):
        zj = json.load(open("%s/pairs_dm%s.json" % (ZW, tag), encoding="utf-8"))
        rows = {}
        for stem, pat in REF_TABLE.items():
            with np.load(pat % tag) as d:
                rows[stem] = int(d["entry"].size)
                if stem == "z":
                    rows["z_os"] = int(d["os"].sum())
                    rows["z_ss"] = int((~d["os"]).sum())
        counts["A_counts.json"][tag] = {"events": int(zj["entries_in_file"]), "two_muons": int(zj["two_muons"]), "in_acceptance": int(zj["in_acceptance"]),
                                        "rows": {k: rows[k] for k in ("z", "z_os", "z_ss", "charm_os", "charm_ss", "ups_os", "ups_ss")}}
        h = {}
        for stem in ("charm_os", "charm_ss"):
            with np.load(REF_TABLE[stem] % tag) as d:
                g = lambda k: np.asarray(d[k]).astype(np.float64)
                pt1, pt2, e1, e2, f1, f2, q1 = g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
                r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
            steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
            v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
            base = steps & np.isin(cell, ONIA)
            h[stem] = {"steps_in_onia_cell": int(base.sum()), "valid": int((base & v["valid"]).sum())}
            if stem == "charm_os":
                h[stem]["ok"] = int((base & v["ok"]).sum())
        counts["H_counts.json"][tag] = h
    json.dump(counts, open(os.path.join(HERE, "reference_counts.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
