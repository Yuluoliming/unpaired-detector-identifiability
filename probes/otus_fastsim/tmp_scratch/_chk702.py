import numpy as np
from PIL import Image
import json, os
p = os.path.join("docs","figures","progress_2026-11-07","7_02_background_vs_width_bias.png")
im = Image.open(p).convert("L")
a = np.array(im)
H, W = a.shape
print("size", W, H)
ink = a < 200
# find long vertical lines: columns with many ink pixels
colsum = ink.sum(axis=0)
cand = [(x, int(colsum[x])) for x in range(W) if colsum[x] > 0.6*H]
print("long vertical cols:", cand[:20])
# region of the e3_p3 annotation: y ~ 545..650
sub = ink[530:670, :]
xs = np.where(sub.any(axis=0))[0]
print("ink x-range in y530-670:", xs.min(), xs.max())
# print runs of ink columns in that band
runs=[]
prev=-5; start=None
for x in xs:
    if x != prev+1:
        if start is not None: runs.append((start,prev))
        start=x
    prev=x
runs.append((start,prev))
print("runs:", runs)
