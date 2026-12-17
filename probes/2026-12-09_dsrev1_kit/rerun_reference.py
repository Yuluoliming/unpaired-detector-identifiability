# -*- coding: utf-8 -*-
"""Kit of DSREV1: re-run the EXISTING code into NEW files, to see that the stored reference arrays are what the code computes today.

Nothing existing is written: the output folder is D:/otus_program_data/dsrev1_ref/rerun/.  Existing modules are imported and
their output paths are redirected by assigning to their module attributes; thread pools are limited to 4 workers.
usage: python -B rerun_reference.py A      # zw_extract.py and dc_extract.py on both files  (about a minute)
       python -B rerun_reference.py ZJ     # the loops of gt_data_z.py, nd_data_vtx.py and ds_data.py  (about a minute)
       python -B rerun_reference.py D      # gt_pass.sim_pairs + build_map
Each stage prints, for every array, the largest absolute difference to the stored array (0.0 expected up to the order of summation).
"""
import concurrent.futures as cf
import glob
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "C:/Users/AhrixMarin/Desktop/otus_program"
P = ROOT + "/probes"
OUT = "D:/otus_program_data/dsrev1_ref/rerun"
os.makedirs(OUT, exist_ok=True)
for d in ("2026-12-09_z_wing_global_tracks", "2026-12-03_displaced_charmonium", "2026-12-03_network_step2_data", "2026-12-03_decay_point_selection", "2026-12-09_global_track_rule"):
    sys.path.insert(0, P + "/" + d)
T4 = lambda n: cf.ThreadPoolExecutor(4)


def cmp(tag, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return "%s: shape/dtype differ %s %s vs %s %s" % (tag, a.shape, a.dtype, b.shape, b.dtype)
    if a.dtype.kind == "f":
        d = np.nanmax(np.abs(a - b)) if a.size else 0.0
        return "%s: max|diff| %.3e  max|ref| %.3e  unequal %d" % (tag, d, np.nanmax(np.abs(b)) if a.size else 0.0, int((a != b).sum()))
    return "%s: unequal %d" % (tag, int((a != b).sum()))


def stage_A():
    import zw_extract as Z
    import dc_extract as C
    Z.OUT = OUT
    Z.ThreadPoolExecutor = T4
    for name, path in (("dmB", "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root"), ("dmC", "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root")):
        sys.argv = ["zw_extract.py", name, path]
        Z.main()
        a, b = np.load(OUT + "/pairs_%s.npz" % name), np.load("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_%s.npz" % name)
        for k in b.files:
            print("A1 %s %s" % (name, cmp(k, a[k], b[k])))
    C.OUT = OUT + "/dxy"
    C.HERE = OUT
    C.ThreadPoolExecutor = T4
    sys.argv = ["dc_extract.py"]
    C.main()
    for f in sorted(glob.glob("D:/otus_program_data/dimuon_dxy_v1/*.npz")):
        a, b = np.load(OUT + "/dxy/" + os.path.basename(f)), np.load(f)
        print("A2 %s: " % os.path.basename(f) + " | ".join(cmp(k, a[k], b[k]) for k in b.files if cmp(k, a[k], b[k]).split("unequal ")[-1] != "0" or True)[:2000])


def stage_ZJ():
    import nd_data as D
    from dc_common import mass
    from dc_origin import decay_point
    NF, NBIN = D.NF, D.NBIN
    # ---- Z: the loop of gt_data_z.main
    import gt_common as G
    cfg = D.RES["Z"]
    hw = np.load(P + "/2026-12-03_network_step2_data/nd_windows.npz")["hw_Z"]
    acc = {v: (np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 4, 8))) for v in ("_same", "_glob", "_globdxy")}
    for p in sorted(glob.glob("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm?.npz")):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, e1, e2, f1, f2, q1 = g("m"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            opp = np.asarray(d["os"]).astype(bool)
            fold = np.asarray(d["entry"]).astype(np.int64) % NF
        base = (m >= cfg["read"][0]) & (m < cfg["read"][1])
        ok = G.has_ip(r1, r2, s1, s2)
        sel = {"_same": base, "_glob": base & ok, "_globdxy": base & ok & (np.abs(r1) < 0.05) & (np.abs(r2) < 0.05)}
        pos1 = q1 > 0
        for var, (os_, ss_) in acc.items():
            k = sel[var] & opp
            ep, en = np.where(pos1, e1, e2)[k], np.where(pos1, e2, e1)[k]
            fp, fn = np.where(pos1, f1, f2)[k], np.where(pos1, f2, f1)[k]
            D.fill(os_, cfg, hw, D.row_of(ep, fp, en, fn), fold[k], m[k], 1.0)
            k = sel[var] & ~opp
            D.fill(ss_, cfg, hw, D.row_of(e1[k], f1[k], e2[k], f2[k]), fold[k], m[k], 0.5)
            D.fill(ss_, cfg, hw, D.row_of(e2[k], f2[k], e1[k], f1[k]), fold[k], m[k], 0.5)
    for var, (os_, ss_) in acc.items():
        np.savez_compressed(OUT + "/Z%s.npz" % var, os=os_, ss=ss_, band=np.zeros((NF, NBIN, 2)))
        if var != "_same":
            ref = np.load(P + "/2026-12-03_network_step2_data/nd_data_Z%s.npz" % var)
            print("Z%s os: %s ; ss: %s" % (var, cmp("os", os_, ref["os"]), cmp("ss", ss_, ref["ss"])))
    # ---- J: the loops of nd_data_vtx.main and ds_data.main
    cfg = D.RES["J"]
    hw = np.load(P + "/2026-12-03_network_step2_data/nd_windows.npz")["hw_J"]
    var5 = {"_same": (False, False, None), "_drop": (False, True, "ok"), "_vtx": (True, False, None), "_vtxdrop": (True, True, "ok"), "_rule": (True, False, "valid")}
    accJ = {v: (np.zeros((NF, NBIN, 4, 8)), np.zeros((NF, NBIN, 2))) for v in var5}
    for p in sorted(glob.glob("D:/otus_program_data/dimuon_dxy_v1/charm_*.npz")):
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            entry = np.asarray(d["entry"]).astype(np.int64)
        steps = (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        v = decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
        mc = np.where(v["ok"], mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        pos1 = q1 > 0
        fold = entry % NF
        for var, (moved, _, flag) in var5.items():
            mm = mc if moved else m
            a1, a2 = (v["f1v"], v["f2v"]) if moved else (f1, f2)
            keep = steps & (mm >= cfg["read"][0]) & (mm < cfg["read"][1])
            if flag:
                keep &= v[flag]
            ep, en = np.where(pos1, e1, e2)[keep], np.where(pos1, e2, e1)[keep]
            fp, fn = np.where(pos1, a1, a2)[keep], np.where(pos1, a2, a1)[keep]
            row, fo, mk = D.row_of(ep, fp, en, fn), fold[keep], mm[keep]
            os_, band = accJ[var]
            D.fill(os_, cfg, hw, row, fo, mk, 1.0)
            x = mk - cfg["m0"]
            for b, sel in enumerate(((x >= -D.BAND_J[1]) & (x < -D.BAND_J[0]), (x >= D.BAND_J[0]) & (x < D.BAND_J[1]))):
                band[:, :, b] += np.bincount((fo * NBIN + row)[sel], minlength=NF * NBIN).reshape(NF, NBIN)
    for var, (os_, band) in accJ.items():
        np.savez_compressed(OUT + "/J%s.npz" % var, os=os_, band=band)
        ref = np.load(P + "/2026-12-03_network_step2_data/nd_data_J%s.npz" % var)
        print("J%s os: %s ; band: %s" % (var, cmp("os", os_, ref["os"]), cmp("band", band, ref["band"])))


def stage_D():
    import gt_pass as GP
    s, n_pairs, n_sel = GP.sim_pairs()
    p, n_all, n_ok, level = GP.build_map(s)
    ref = np.load(P + "/2026-12-09_global_track_rule/gt_pass_map.npz")
    print("D counts", n_pairs, n_sel)
    for k, a in (("p", p), ("n_all", n_all), ("n_ok", n_ok), ("level", level)):
        print("D", cmp(k, a, ref[k]))


if __name__ == "__main__":
    {"A": stage_A, "ZJ": stage_ZJ, "D": stage_D}[sys.argv[1]]()
