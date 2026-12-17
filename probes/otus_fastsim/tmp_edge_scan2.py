import glob, os
from PIL import Image
import numpy as np
bad=[]
for p in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/*.png")):
    im=Image.open(p).convert("L")
    a=np.asarray(im)
    h,w=a.shape
    nonwhite = a < 245
    if not nonwhite.any():
        bad.append((os.path.basename(p),"blank")); continue
    ys,xs=np.nonzero(nonwhite)
    l,r,t,b = xs.min(), w-1-xs.max(), ys.min(), h-1-ys.max()
    size = "full" if (w,h)==(3000,1680) else ("half" if (w,h)==(1500,1260) else f"{w}x{h}")
    if min(l,r,t,b) < 9:
        bad.append((os.path.basename(p), f"l{l} r{r} t{t} b{b} {size}"))
print("figs:", len(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/*.png")))
print("edge problems:", len(bad))
for x in bad: print(" ", x)
