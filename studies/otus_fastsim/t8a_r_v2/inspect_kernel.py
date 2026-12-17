# -*- coding: utf-8 -*-
import importlib.util, json, os, sys
import numpy as np

KFILE = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2", "fsr_kernel_v1.npz")
FSRDIR = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2")

spec = importlib.util.spec_from_file_location("u3x", os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t8a_u3_extract.py"))
u3x = importlib.util.module_from_spec(spec); spec.loader.exec_module(u3x)

z = np.load(KFILE, allow_pickle=False)
keys = sorted(z.files)
print("nkeys", len(keys))
for k in keys:
    if k.startswith(("443__", "100443__", "553__", "23__")):
        print(k, z[k].shape, z[k].dtype)

# --- Z: kernel order should equal row order of z_fsr_v2.npz
zd = dict(np.load(os.path.join(FSRDIR, "z_fsr_v2.npz"), allow_pickle=False))
kb = u3x.kernel_block(zd, "onia", need_angles=True)
for f in ("x1","dth1","dphi1","x2","dth2","dphi2"):
    a = np.asarray(z["23__onia_bin0_" + f], np.float64)
    b = np.asarray(kb[f], np.float64)
    d = np.abs(a-b)
    print("Z", f, "n", a.size, b.size, "maxabs", float(d.max()), "maxrel", float((d/np.maximum(np.abs(b),1e-12)).max()))

# --- onia: per bin concatenation of [unbiased, biased] in row order
PT = u3x.PT_EDGES
def binidx(pt):
    return np.clip(np.searchsorted(PT, pt, side="right") - 1, 0, 2)
for name, state in (("jpsi","443"), ("ups1s","553")):
    d0 = dict(np.load(os.path.join(FSRDIR, name + "_fsr_v2.npz"), allow_pickle=False))
    d1 = dict(np.load(os.path.join(FSRDIR, name + "_bias_fsr_v2.npz"), allow_pickle=False))
    k0 = u3x.kernel_block(d0, "onia", need_angles=True)
    k1 = u3x.kernel_block(d1, "onia", need_angles=True)
    b0, b1 = binidx(d0["onia_pt"]), binidx(d1["onia_pt"])
    for b in range(3):
        n0, n1 = int((b0==b).sum()), int((b1==b).sum())
        got = int(np.asarray(z[state+"__onia_bin%d_x1" % b]).size)
        print(name, "bin", b, "n0", n0, "n1", n1, "kernel", got, "match", got==n0+n1)
        if got == n0+n1:
            for f in ("x1","dth1","dphi1","x2","dth2","dphi2"):
                exp = np.concatenate([np.asarray(k0[f], np.float64)[b0==b], np.asarray(k1[f], np.float64)[b1==b]])
                arr = np.asarray(z[state+"__onia_bin%d_%s" % (b,f)], np.float64)
                d = np.abs(arr-exp)
                print("   ", f, "maxabs", float(d.max()), "maxrel", float((d/np.maximum(np.abs(exp),1e-12)).max()))
            w0 = np.asarray(d0["weight"], np.float64)[b0==b]
            w1 = np.asarray(d1["weight"], np.float64)[b1==b]
            wexp = np.concatenate([w0, w1])
            wgot = np.asarray(z[state+"__onia_bin%d_weight" % b], np.float64)
            print("    w maxabs", float(np.abs(wgot-wexp).max()), "sum", float(wgot.sum()))
