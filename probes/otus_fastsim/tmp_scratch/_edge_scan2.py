import glob, os
from PIL import Image
import numpy as np
bad=[]
files=sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/*.png"))
for p in files:
    im=Image.open(p).convert("L")
    a=np.asarray(im); h,w=a.shape
    nw = a < 245
    if not nw.any():
        bad.append((os.path.basename(p),"blank")); continue
    ys,xs=np.nonzero(nw)
    l,r,t,b = int(xs.min()), int(w-1-xs.max()), int(ys.min()), int(h-1-ys.max())
    size = "full" if (w,h)==(3000,1680) else ("half" if (w,h)==(1500,1260) else f"{w}x{h}")
    if min(l,r,t,b) < 9:
        bad.append((os.path.basename(p), f"l{l} r{r} t{t} b{b} {size}"))
print("figs:", len(files))
print("edge problems:", len(bad))
for x in bad: print(" ", x)
