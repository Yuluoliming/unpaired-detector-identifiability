# -*- coding: utf-8 -*-
"""The pool of full-simulation pairs for world F (probe; CPU; simulation only).  See DESIGN.md, part B, piece 1.

Selection: the muon definition and the pair selection of task_book/G3_payload/g3fit3.py:build_pool_z (caliber B',
reco pT > 3.5 GeV, |reco eta| < 2.4, reco charge != 0; events with exactly two such muons; opposite reconstructed
charges; nMuon == 2; opposite generated charges) WITHOUT its restriction to the six cells of the twelve-parameter
grid; then both muons inside the kernel's declared range (generated pT in [3.5, 200) GeV, |generated eta| < 2.4).
Pairs are formed per split, as build_pool_z does.

Pool format (as build_pool_z): n, and arrays of length 2n (first muons, then second muons): q (generated charge),
pt (float32), gpt (float64), eta, phi (float32: generated), rpt, reta, rphi (float64: the full simulation's
reconstruction); per pair: split, event.

KB1 (DESIGN.md; KF_SAMPLE=vt, not smoke): the pool of g3fit3.build_pool_z() is contained in mine taken before the
kernel-range requirement, with identical values, and has 812,985 pairs.

usage: [KF_SMOKE=1] [KF_SAMPLE=vt|all] [KF_KB1=1] python -B kf_pool.py -> CACHE/kf_pool<TAG>.npz, kf_pool<TAG>.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kf_common as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def build():
    good, nread = C.good_muons()
    parts, info = [], {"rows_read_per_split": nread, "good_muons": int(good["split"].size)}
    for code in C.SPLITS:
        m = good["split"] == code
        rows = {k: v[m] for k, v in good.items()}
        ev = rows["event_index"].astype(np.int64)
        order = np.lexsort((rows["muon_index"].astype(np.int64), ev))
        ev_s = ev[order]
        first = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1]])
        count = np.diff(np.r_[first, ev_s.size])
        a, b = order[first[count == 2]], order[first[count == 2] + 1]
        opp = rows["reco_charge"][a].astype(np.int64) * rows["reco_charge"][b].astype(np.int64) < 0
        n2 = rows["nMuon"][a] == 2
        gopp = rows["gen_charge"][a].astype(np.int64) * rows["gen_charge"][b].astype(np.int64) < 0
        keep = opp & n2 & gopp
        rng = C.in_range(rows["gen_pt"][a], rows["gen_eta"][a]) & C.in_range(rows["gen_pt"][b], rows["gen_eta"][b])
        info["split_%d" % code] = {"events_with_two_good_muons": int(a.size), "opposite_reco_charge": int(opp.sum()), "and_nMuon_2": int((opp & n2).sum()),
                                   "and_opposite_generated_charge": int(keep.sum()), "and_inside_the_kernel_range": int((keep & rng).sum())}
        parts.append({"a": {k: rows[k][a[keep]] for k in C.COLS}, "b": {k: rows[k][b[keep]] for k in C.COLS}, "rng": rng[keep]})
    two = lambda key, dtype, sel: np.concatenate([p["a"][key][sel(p)] for p in parts] + [p["b"][key][sel(p)] for p in parts]).astype(dtype)

    def pool(sel):
        return {"n": int(sum(int(sel(p).sum()) for p in parts)),
                "q": two("gen_charge", np.int8, sel), "pt": two("gen_pt", np.float32, sel), "gpt": two("gen_pt", np.float64, sel),
                "eta": two("gen_eta", np.float32, sel), "phi": two("gen_phi", np.float32, sel),
                "rpt": two("reco_pt", np.float64, sel), "reta": two("reco_eta", np.float64, sel), "rphi": two("reco_phi", np.float64, sel),
                "rq": two("reco_charge", np.int8, sel),
                "split": np.concatenate([p["a"]["split"][sel(p)] for p in parts]).astype(np.int8),
                "event": np.concatenate([p["a"]["event_index"][sel(p)] for p in parts]).astype(np.int64)}

    return pool(lambda p: p["rng"]), pool(lambda p: np.ones(p["rng"].size, dtype=bool)), info


def kb1(before):
    """The G3 library's pool against mine (before the kernel-range requirement)."""
    sys.path.insert(0, os.path.join(C.ROOT, "task_book", "G3_payload"))
    import g3fit3 as G3
    G3.setup()
    ref, _ = G3.build_pool_z()
    n, m = int(ref["n"]), int(before["n"])
    key = lambda P, k: P["split"].astype(np.int64) * (1 << 40) + P["event"]
    mine = {int(v): i for i, v in enumerate(key(before, 0))}
    idx = np.array([mine.get(int(v), -1) for v in key(ref, 0)], dtype=np.int64)
    found = bool((idx >= 0).all())
    same = False
    if found:
        two = np.concatenate([idx, m + idx])
        same = all(np.array_equal(ref[k], before[k][two]) for k in ("q", "pt", "gpt", "eta", "phi", "rpt", "reta", "rphi"))
    return {"pairs_of_build_pool_z": n, "expected": 812985, "all_events_found_in_mine": found, "values_identical": bool(same),
            "pass": bool(n == 812985 and found and same)}


def main():
    t0 = time.time()
    os.makedirs(C.CACHE, exist_ok=True)
    pool, before, info = build()
    info.update({"label": "probe; pool of full-simulation pairs for world F", "sample": C.SAMPLE, "smoke": C.SMOKE, "pairs": pool["n"],
                 "pairs_before_the_kernel_range": before["n"]})
    m = C.mass(pool["rpt"][:pool["n"]], pool["reta"][:pool["n"]], pool["rphi"][:pool["n"]], pool["rpt"][pool["n"]:], pool["reta"][pool["n"]:], pool["rphi"][pool["n"]:])
    info["pairs_with_reco_mass_77_105"] = int(((m >= 77.0) & (m < 105.0)).sum())
    info["pairs_with_reco_mass_81_101"] = int(((m >= 81.0) & (m < 101.0)).sum())
    info["reco_charge_equals_generated"] = bool(np.array_equal(pool["rq"], pool["q"]))
    if os.environ.get("KF_KB1", "0") == "1":
        info["KB1"] = kb1(before)
        print("KB1: " + json.dumps(info["KB1"]), flush=True)
    np.savez(os.path.join(C.CACHE, "kf_pool%s.npz" % C.TAG), **pool)
    info["wall_s"] = time.time() - t0
    json.dump(info, open(os.path.join(C.HERE, "kf_pool%s.json" % C.TAG), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "KB1"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
