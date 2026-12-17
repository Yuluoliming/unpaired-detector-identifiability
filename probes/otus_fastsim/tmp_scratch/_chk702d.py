import numpy as np
from PIL import Image
im = Image.open("C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/7_02_background_vs_width_bias.png")
a = np.array(im.convert("L")); H,W = a.shape
ink = a < 200
colsum = ink.sum(axis=0)
print("size", W, H)
print("long vertical cols:", [(x,int(colsum[x])) for x in range(W) if colsum[x] > 0.55*H])
sub = ink[530:680, :]
xs = np.where(sub.any(axis=0))[0]
runs=[]; prev=-5; start=None
for x in xs:
    if x != prev+1:
        if start is not None: runs.append((int(start),int(prev)))
        start=x
    prev=x
runs.append((int(start),int(prev)))
print("y530-680 runs:", runs)
im.crop((700, 480, 1300, 720)).resize((600*3, 240*3), Image.LANCZOS).save("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_c702w.png")
