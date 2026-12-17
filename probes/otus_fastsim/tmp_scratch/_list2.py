# -*- coding: utf-8 -*-
import os, glob, datetime, numpy as np
from PIL import Image
base = r"C:\Users\AhrixMarin\Desktop\otus_program\figures\otus_fastsim\progress_2026-11-07"
tab = r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs\tables\progress_2026-11-07"
print("== tables ==")
for f in sorted(glob.glob(os.path.join(tab, "*"))):
    st = os.stat(f)
    print("%-56s %8d %s" % (os.path.basename(f), st.st_size, datetime.datetime.fromtimestamp(st.st_mtime).strftime("%H:%M:%S")))
print("== 3_01 ink ==")
im = Image.open(os.path.join(base, "3_01_truth_residual_examples.png"))
w, h = im.size
a = np.array(im.convert("L"))
ys, xs = np.where(a < 250)
print(im.size, "ink x", xs.min(), xs.max(), "y", ys.min(), ys.max())
im.crop((int(0.10*w), int(0.03*h), int(0.42*w), int(0.34*h))).resize((980,640)).save(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\_c31b.png")
print("saved crop")
