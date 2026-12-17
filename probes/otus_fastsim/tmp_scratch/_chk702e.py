import numpy as np
from PIL import Image
im = Image.open("C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/7_02_background_vs_width_bias.png")
a = np.array(im.convert("L")); H,W = a.shape
ink = a < 200
sub = ink[520:700, 700:1260]
xs = np.where(sub.any(axis=0))[0] + 700
print("label-band ink x:", int(xs.min()), int(xs.max()), "right spine 1169")
im.crop((700, 470, 1300, 720)).resize((600*3, 250*3), Image.LANCZOS).save("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_c702x.png")
