# -*- coding: utf-8 -*-
"""Inspect the kit arrays and the frozen library interfaces.  Read only."""
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
KIT = r"D:\otus_program_data\gdrv2_kit"

for name in ("ref1", "out1", "vm_000_100", "vm_100_200", "vmf_000_100"):
    with np.load(KIT + "\\" + name + ".npz") as z:
        print("==", name)
        for k in z.files:
            a = z[k]
            print("   ", k, a.shape, a.dtype, (float(a.ravel()[0]) if a.size else None))
