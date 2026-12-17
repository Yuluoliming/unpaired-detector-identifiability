# -*- coding: utf-8 -*-
"""S2: rows of step two for M (existing pair files) and M u X; thin drivers around nd_data.fill / row_of, gt_common.has_ip, dc_origin.decay_point.
usage: python -B ev_rows.py monly | full
  monly  -> known answer KE2 (M only against nd_data_Z_glob.npz and nd_data_J_rule.npz); outputs to the cache folder
  full   -> writes probes/2026-12-03_network_step2_data/nd_data_Z_glob_g2.npz and nd_data_J_rule_g2.npz
"""
import glob
import json
import os
import sys
import time

from ev_common import *  # noqa
import nd_data as D  # noqa: E402
import gt_common as G  # noqa: E402
from dc_common import mass  # noqa: E402
from dc_origin import decay_point  # noqa: E402

STEP2 = os.path.join(PROBES, "2026-12-03_network_step2_data")
NF, NBIN = D.NF, D.NBIN


def z_sources(with_x):
    src = []
    for p in sorted(glob.glob("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm?.npz")):
        with np.load(p) as d:
            src.append(("M:" + os.path.basename(p), {k: np.asarray(d[k]) for k in ("m", "pt1", "pt2", "eta1", "eta2", "phi1", "phi2", "q1", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "os", "entry")}))
    if with_x:
        for tag, v in zip("BC", load_x("z")):
            src.append(("X:" + tag, v))
    return src


def build_Z(with_x):
    cfg = D.RES["Z"]
    hw = np.load(os.path.join(STEP2, "nd_windows.npz"))["hw_Z"]
    os_, ss_ = np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 4, 8))
    cnt = {"M": [0, 0], "X": [0, 0]}
    for name, d in z_sources(with_x):
        g = lambda k: np.asarray(d[k]).astype(np.float64)
        m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
        r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        opp = np.asarray(d["os"]).astype(bool)
        fold = np.asarray(d["entry"]).astype(np.int64) % NF
        base = (m >= cfg["read"][0]) & (m < cfg["read"][1])
        sel = base & G.has_ip(r1, r2, s1, s2)
        pos1 = q1 > 0
        k = sel & opp
        ep, en = np.where(pos1, e1, e2)[k], np.where(pos1, e2, e1)[k]
        fp, fn = np.where(pos1, f1, f2)[k], np.where(pos1, f2, f1)[k]
        D.fill(os_, cfg, hw, D.row_of(ep, fp, en, fn), fold[k], m[k], 1.0)
        cnt[name[0]][0] += int(k.sum())
        k = sel & ~opp
        D.fill(ss_, cfg, hw, D.row_of(e1[k], f1[k], e2[k], f2[k]), fold[k], m[k], 0.5)
        D.fill(ss_, cfg, hw, D.row_of(e2[k], f2[k], e1[k], f1[k]), fold[k], m[k], 0.5)
        cnt[name[0]][1] += int(k.sum())
        print("  Z %s done" % name, flush=True)
    return os_, ss_, cnt


def j_sources(with_x):
    src = []
    for p in sorted(glob.glob("D:/otus_program_data/dimuon_dxy_v1/charm_*.npz")):
        with np.load(p) as d:
            src.append(("M:" + os.path.basename(p), {k: np.asarray(d[k]) for k in d.files}))
    if with_x:
        for tag, v in zip("BC", load_x("charm", "os")):
            src.append(("X:" + tag, v))
    return src


def build_J(with_x):
    cfg = D.RES["J"]
    hw = np.load(os.path.join(STEP2, "nd_windows.npz"))["hw_J"]
    os_, band = np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 2))
    cnt = {"M": 0, "X": 0, "M_window": 0, "X_window": 0}
    for name, d in j_sources(with_x):
        g = lambda k: np.asarray(d[k]).astype(np.float64)
        m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
        r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
        entry = np.asarray(d["entry"]).astype(np.int64)
        steps = (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mc = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        pos1 = q1 > 0
        fold = entry % NF
        inread = steps & (mc >= cfg["read"][0]) & (mc < cfg["read"][1])
        keep = inread & v["valid"]
        ep, en = np.where(pos1, e1, e2)[keep], np.where(pos1, e2, e1)[keep]
        fp, fn = np.where(pos1, v["f1v"], v["f2v"])[keep], np.where(pos1, v["f2v"], v["f1v"])[keep]
        row, fo, mk = D.row_of(ep, fp, en, fn), fold[keep], mc[keep]
        D.fill(os_, cfg, hw, row, fo, mk, 1.0)
        x = mk - cfg["m0"]
        for b, sel in enumerate(((x >= -D.BAND_J[1]) & (x < -D.BAND_J[0]), (x >= D.BAND_J[0]) & (x < D.BAND_J[1]))):
            band[:, :, b] += np.bincount((fo * NBIN + row)[sel], minlength=NF * NBIN).reshape(NF, NBIN)
        cnt[name[0]] += int(keep.sum())
        cnt[name[0] + "_window"] += int((steps & (m >= 2.95) & (m < 3.25) & v["valid"]).sum())
        print("  J %s done" % name, flush=True)
    return os_, band, cnt


def main():
    mode = sys.argv[1]
    t0 = time.time()
    with_x = mode == "full"
    zo, zs, zc = build_Z(with_x)
    jo, jb, jc = build_J(with_x)
    ss_J = np.load(os.path.join(STEP2, "nd_data_J.npz"))["ss"]
    rep = {"mode": mode, "Z_pairs_read_range_77_105_rule": zc, "J_pairs_read_range_rule_above_steps": jc}
    if mode == "monly":
        for nm, mine, ref in (("Z_glob", {"os": zo, "ss": zs, "band": np.zeros((NF, NBIN, 2))}, np.load(os.path.join(STEP2, "nd_data_Z_glob.npz"))),
                              ("J_rule", {"os": jo, "ss": ss_J, "band": jb}, np.load(os.path.join(STEP2, "nd_data_J_rule.npz")))):
            rep["KE2_" + nm] = {k: {"largest_abs_difference": float(np.abs(mine[k] - ref[k]).max()), "scale": float(np.abs(ref[k]).max()), "shape_equal": bool(mine[k].shape == ref[k].shape), "dtype_equal": bool(mine[k].dtype == ref[k].dtype)} for k in ref.files}
            print("KE2", nm, json.dumps(rep["KE2_" + nm]), flush=True)
    else:
        np.savez_compressed(os.path.join(STEP2, "nd_data_Z_glob_g2.npz"), os=zo, ss=zs, band=np.zeros((NF, NBIN, 2)))
        np.savez_compressed(os.path.join(STEP2, "nd_data_J_rule_g2.npz"), os=jo, ss=ss_J, band=jb)
        ref = {"Z": np.load(os.path.join(STEP2, "nd_data_Z_glob.npz")), "J": np.load(os.path.join(STEP2, "nd_data_J_rule.npz"))}
        new = {"Z": np.load(os.path.join(STEP2, "nd_data_Z_glob_g2.npz")), "J": np.load(os.path.join(STEP2, "nd_data_J_rule_g2.npz"))}
        rep["layout_check"] = {r: {k: [list(new[r][k].shape) == list(ref[r][k].shape), str(new[r][k].dtype) == str(ref[r][k].dtype)] for k in ref[r].files} for r in ref}
    rep["seconds"] = time.time() - t0
    print(json.dumps(rep, default=float), flush=True)
    json.dump(rep, open(os.path.join(HERE, "ev_rows_%s.json" % mode), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
