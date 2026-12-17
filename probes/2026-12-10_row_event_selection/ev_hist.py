# -*- coding: utf-8 -*-
"""S3: spectrum-fit histograms for M and M u X; the loops of gi_data.main and ni_data.main with the file lists extended (probe; CPU).
fill() of both modules, grid.assign, dc_origin.decay_point and dc_common.mass are the existing functions.
usage: python -B ev_hist.py monly | full   (monly: known answer KE3 against gi_data.npz and ni_data.npz; full: ev_hist_gi.npz, ev_hist_ni.npz)
"""
import glob
import json
import os
import sys
import time

from ev_common import *  # noqa
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_global_track_rule", "interp"))
import gi_data as GD  # noqa: E402
import ni_data as ND  # noqa: E402
import ho_common as H  # noqa: E402
import gt_common as G  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402


def src_gi(reg, with_x):
    if reg == "Ups":
        yield from (("os", p, None) for p in GD.UPS_OS)
        yield from (("ss", p, None) for p in GD.UPS_SS)
        if with_x:
            for v, s in zip(load_x("upsilon", "os"), "BC"):
                yield ("os", "X:" + s, v)
            for v, s in zip(load_x("upsilon", "ss"), "BC"):
                yield ("ss", "X:" + s, v)
    else:
        yield from ((None, p, None) for p in GD.Z_FILES)
        if with_x:
            for v, s in zip(load_x("z"), "BC"):
                yield (None, "X:" + s, v)


def build_gi(with_x):
    out = {}
    for reg in ("Ups", "Z"):
        nb = H.edges(reg).size - 1
        for sg in ("os", "ss"):
            for ver in ("all", "glob"):
                out["%s_%s_%s" % (reg, sg, ver)] = np.zeros((20, H.NPT, nb))
    for reg in ("Ups", "Z"):
        kind = H.REGIONS[reg][4]
        cells = H.ONIA_CELLS if kind == "onia" else H.Z_CELLS
        for sg0, p, pre in src_gi(reg, with_x):
            if pre is None:
                v = GD.load(p)
            else:
                v = {k: np.asarray(pre[k], dtype=np.float64) for k in GD.COLS}
                v["os"] = np.asarray(pre["os"]).astype(bool)
            cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
            lo, hi = np.minimum(v["pt1"], v["pt2"]), np.maximum(v["pt1"], v["pt2"])
            base = cell >= 0
            if kind == "onia":
                base = base & (lo >= 8.0) & (hi >= 13.0)
            ptp = np.hypot(v["pt1"] * np.cos(v["phi1"]) + v["pt2"] * np.cos(v["phi2"]), v["pt1"] * np.sin(v["phi1"]) + v["pt2"] * np.sin(v["phi2"]))
            gl = G.has_ip(v["dxy1"], v["dxy2"], v["dxyErr1"], v["dxyErr2"])
            signs = {sg0: np.ones(cell.size, bool)} if sg0 else {"os": v["os"], "ss": ~v["os"]}
            for sg, ssel in signs.items():
                for ver, sel in (("all", base & ssel), ("glob", base & ssel & gl)):
                    GD.fill(out["%s_%s_%s" % (reg, sg, ver)], cell, ptp, v["m"], sel, reg, cells)
            print("  gi %s %s" % (reg, os.path.basename(p) if pre is None else p), flush=True)
    return out


def build_ni(with_x):
    out = {}
    for reg in ND.CHARM:
        nb = H.edges(reg).size - 1
        for k in ("os", "ss", "os_all", "ss_all"):
            out["%s_%s" % (reg, k)] = np.zeros((20, H.NPT, nb))
    srcs = [("os", p, None) for p in sorted(glob.glob(os.path.join(ND.OS_SRC, "charm_*.npz")))] + [("ss", p, None) for p in sorted(glob.glob(os.path.join(ND.SS_SRC, "charm_*.npz")))]
    if with_x:
        srcs += [("os", "X:" + s, v) for v, s in zip(load_x("charm", "os"), "BC")] + [("ss", "X:" + s, v) for v, s in zip(load_x("charm", "ss"), "BC")]
    for sg, p, pre in srcs:
        if pre is None:
            with np.load(p) as d:
                g = lambda k: np.asarray(d[k]).astype(np.float64)
                m, pt1, pt2, e1, e2, f1, f2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2")
                r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
                q1 = g("q1")
        else:
            g = lambda k: np.asarray(pre[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            q1 = g("q1")
        cell = np.asarray(grid.assign(pt1, e1, pt2, e2)["cell"])
        steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        pt_st = np.hypot(pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2))
        if sg == "os":
            v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
            mc = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
            pt_mv = np.hypot(pt1 * np.cos(v["f1v"]) + pt2 * np.cos(v["f2v"]), pt1 * np.sin(v["f1v"]) + pt2 * np.sin(v["f2v"]))
            for reg in ND.CHARM:
                ND.fill(out[reg + "_os"], reg, cell, pt_mv, mc, steps & v["valid"])
                ND.fill(out[reg + "_os_all"], reg, cell, pt_st, m, steps)
        else:
            valid = (np.abs(r1) < 50.0) & (np.abs(r2) < 50.0) & (s1 > 0.0) & (s1 < 10.0) & (s2 > 0.0) & (s2 < 10.0)
            for reg in ND.CHARM:
                ND.fill(out[reg + "_ss"], reg, cell, pt_st, m, steps & valid)
                ND.fill(out[reg + "_ss_all"], reg, cell, pt_st, m, steps)
        print("  ni %s %s" % (sg, os.path.basename(p) if pre is None else p), flush=True)
    return out


def main():
    mode = sys.argv[1]
    with_x = mode == "full"
    t0 = time.time()
    gi, ni = build_gi(with_x), build_ni(with_x)
    rep = {"mode": mode}
    if mode == "monly":
        rg, rn = np.load(os.path.join(PROBES, "2026-12-09_global_track_rule", "interp", "gi_data.npz")), np.load(os.path.join(PROBES, "2026-12-04_network_interpolation", "ni_data.npz"))
        rep["KE3_gi"] = {k: {"bins_that_differ": int((gi[k] != rg[k]).sum()), "largest_abs_difference": float(np.abs(gi[k] - rg[k]).max()), "total": float(gi[k].sum())} for k in gi}
        rep["KE3_ni"] = {k: {"bins_that_differ": int((ni[k] != rn[k]).sum()), "largest_abs_difference": float(np.abs(ni[k] - rn[k]).max()), "total": float(ni[k].sum())} for k in ni}
        rep["keys_missing"] = {"gi": sorted(set(rg.files) - set(gi)), "ni_charm_keys_missing": sorted(k for k in rn.files if k.split("_")[0] in ND.CHARM and k not in ni)}
        rep["KE3_pass"] = bool(all(v["bins_that_differ"] == 0 for d in (rep["KE3_gi"], rep["KE3_ni"]) for v in d.values()))
    else:
        np.savez_compressed(os.path.join(HERE, "ev_hist_gi.npz"), **gi)
        np.savez_compressed(os.path.join(HERE, "ev_hist_ni.npz"), **ni)
        rg, rn = np.load(os.path.join(PROBES, "2026-12-09_global_track_rule", "interp", "gi_data.npz")), np.load(os.path.join(PROBES, "2026-12-04_network_interpolation", "ni_data.npz"))
        rep["totals_G2_vs_M"] = {"gi": {k: [float(gi[k].sum()), float(rg[k].sum())] for k in gi}, "ni": {k: [float(ni[k].sum()), float(rn[k].sum())] for k in ni}}
    rep["seconds"] = time.time() - t0
    print(json.dumps(rep, default=float), flush=True)
    json.dump(rep, open(os.path.join(HERE, "ev_hist_%s.json" % mode), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
