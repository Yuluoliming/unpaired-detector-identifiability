# -*- coding: utf-8 -*-
import sys, json
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
OS_DIR = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"
SS_DIR = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_ss_v1"
KIT = r"D:\otus_program_data\weights_background_review_kit\bkg\signal_shapes.npz"

for d in (OS_DIR, SS_DIR):
    with np.load(d + r"\part-0000.npz") as z:
        print(d)
        for k in z.files:
            a = z[k]
            print("   ", k, a.dtype, a.shape, (a[:5] if a.ndim == 1 else a[:2]))

with np.load(KIT) as z:
    print("signal_shapes keys:", z.files)
    for k in z.files:
        a = z[k]
        print("   ", k, a.dtype, a.shape)
    print("Z_cells", z["Z_cells"])
    print("J_cells", z["J_cells"])
    print("Z_edges", z["Z_edges"])
    print("J_edges", z["J_edges"])
    Zh = z["Z_hist"]
    Jh = z["J_hist"]
    print("Z_hist rowsum", Zh.sum(axis=1))
    print("J_hist rowsum", Jh.sum(axis=1))
