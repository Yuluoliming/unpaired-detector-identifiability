import numpy as np
from PIL import Image
import os
p = os.path.join("docs","figures","progress_2026-11-07","7_02_background_vs_width_bias.png")
a = np.array(Image.open(p).convert("L"))
ink = a < 200
for x in (330, 1170):
    ys = np.where(ink[:, x])[0]
    print("col", x, "y range", ys.min(), ys.max(), "count", len(ys))
# horizontal spans at a few rows near bottom
for y in range(1180, 1130, -10):
    xs = np.where(ink[y, :])[0]
    print("row", y, "n", len(xs), (xs.min(), xs.max()) if len(xs) else None)
