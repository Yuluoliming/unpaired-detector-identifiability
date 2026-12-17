import numpy as np
from PIL import Image
import os
p = os.path.join("docs","figures","progress_2026-11-07","7_02_background_vs_width_bias.png")
a = np.array(Image.open(p).convert("L"))
H, W = a.shape
ink = a < 200
rowsum = ink.sum(axis=1)
longrows = [(y, int(rowsum[y])) for y in range(H) if rowsum[y] > 0.6*W]
print("long horizontal rows:", longrows)
