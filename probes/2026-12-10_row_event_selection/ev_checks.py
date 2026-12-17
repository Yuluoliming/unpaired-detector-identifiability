# -*- coding: utf-8 -*-
"""S5 (KE5) and the counts of X against M per range and sign (probe; CPU)."""
import json
import os

from ev_common import *  # noqa
import gt_common as G  # noqa: E402

M_FILES = {
    ("charm", "os"): "D:/otus_program_data/dimuon_dxy_v1/charm_%s.npz", ("charm", "ss"): "D:/otus_program_data/dimuon_dxy_v1_ss/charm_%s.npz",
    ("upsilon", "os"): "D:/otus_program_data/dimuon_dxy_v1/upsilon_%s.npz", ("upsilon", "ss"): "D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08/ups_ss_%s.npz",
    ("z", None): "D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm%s.npz"}
rep = {"KE5": {}, "counts": {}}
ok = True
for tag in "BC":
    ent_M = {}
    for (r, sg), pat in M_FILES.items():
        with np.load(pat % tag) as d:
            ent_M[(r, sg)] = np.asarray(d["entry"]).astype(np.int64)
    allM = np.unique(np.concatenate(list(ent_M.values())))
    for r in ("charm", "upsilon", "z"):
        with np.load(os.path.join(XDIR, "X_%s_%s.npz" % (r, tag))) as d:
            ex, nm, os_flag = np.asarray(d["entry"]).astype(np.int64), np.asarray(d["nMuon"]), np.asarray(d["os"])
        shared = int(np.isin(ex, allM).sum())
        rep["KE5"]["%s_%s" % (r, tag)] = {"X_pairs": int(ex.size), "events_shared_with_any_M_file_of_the_tag": shared, "min_nMuon": int(nm.min()), "pairs_with_nMuon_lt_3": int((nm < 3).sum())}
        ok = ok and shared == 0 and int(nm.min()) >= 3
rep["KE5_pass"] = bool(ok)
# counts per range and sign under the rule (both muons with a stored impact parameter); M from the existing files, X from the new ones
RNG = {"charm": (2.60, 4.10), "upsilon": (8.50, 11.50), "z": (60.0, 120.0)}
for r in RNG:
    for sg in ("os", "ss"):
        lo, hi = RNG[r]
        if r == "upsilon" and sg == "ss":
            lo, hi = 8.9, 10.9                       # the range of the stored same-sign file
        nm_all = nm_rule = nx = 0
        for tag in "BC":
            key = (r, None) if r == "z" else (r, sg)
            with np.load(M_FILES[key] % tag) as d:
                m = np.asarray(d["m"]).astype(np.float64)
                s = (m >= lo) & (m < hi)
                if r == "z":
                    isos = np.asarray(d["os"]).astype(bool)
                    s &= isos if sg == "os" else ~isos
                ip = G.has_ip(np.asarray(d["dxy1"]).astype(np.float64), np.asarray(d["dxy2"]).astype(np.float64), np.asarray(d["dxyErr1"]).astype(np.float64), np.asarray(d["dxyErr2"]).astype(np.float64))
                nm_all += int(s.sum())
                nm_rule += int((s & ip).sum())
            with np.load(os.path.join(XDIR, "X_%s_%s.npz" % (r, tag))) as d:
                m = np.asarray(d["m"]).astype(np.float64)
                s = (m >= lo) & (m < hi) & (np.asarray(d["os"]).astype(bool) if sg == "os" else ~np.asarray(d["os"]).astype(bool))
                nx += int(s.sum())
        rep["counts"]["%s_%s" % (r, sg)] = {"mass_range": [lo, hi], "M_no_track_requirement": nm_all, "M_under_the_rule": nm_rule, "X": nx, "X_over_M_rule": nx / nm_rule}
        print(r, sg, rep["counts"]["%s_%s" % (r, sg)], flush=True)
json.dump(rep, open(os.path.join(HERE, "ev_checks.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(rep["KE5"]), rep["KE5_pass"])
# the combined extraction record
b = json.load(open(os.path.join(XDIR, "ev_extract_B.json"))); c = json.load(open(os.path.join(XDIR, "ev_extract_C.json")))
tot = {k: b[k] + c[k] for k in ("events", "events_nMuon_ge3", "events_nMuon2", "events_X")}
tot["X_pairs"] = {r: {sg: b["X_pairs"][r][sg] + c["X_pairs"][r][sg] for sg in ("os", "ss")} for r in RNG}
json.dump({"label": "probe; data product", "B": b, "C": c, "total": tot, "KE1_expected": {"B": {"charm": 1248657, "upsilon": 342919, "z": 2262847}, "C": {"charm": 1849807, "upsilon": 497411, "z": 3577338}},
           "KE1_pass": bool(b["KE1_pairs"] == {"charm": 1248657, "upsilon": 342919, "z": 2262847} and c["KE1_pairs"] == {"charm": 1849807, "upsilon": 497411, "z": 3577338})},
          open(os.path.join(HERE, "ev_extract.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(tot))
