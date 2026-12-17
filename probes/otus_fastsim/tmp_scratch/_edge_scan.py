import glob, os, json
import numpy as np
from PIL import Image
rows=[]
for p in sorted(glob.glob(r"C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/*.png")):
    im=Image.open(p).convert("L")
    a=np.asarray(im)
    ink=a<250
    H,W=ink.shape
    cols=np.where(ink.any(axis=0))[0]; rowsy=np.where(ink.any(axis=1))[0]
    if len(cols)==0: continue
    m=dict(f=os.path.basename(p), left=int(cols[0]), right=int(W-1-cols[-1]), top=int(rowsy[0]), bottom=int(H-1-rowsy[-1]))
    if min(m['left'],m['right'],m['top'],m['bottom'])<8: rows.append(m)
for m in rows: print(m)
print("total", len(rows))
