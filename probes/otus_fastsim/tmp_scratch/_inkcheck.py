# -*- coding: utf-8 -*-
import numpy as np
from PIL import Image
base = r"C:\Users\AhrixMarin\Desktop\otus_program\figures\otus_fastsim\progress_2026-11-07"
for name in ["3_01_truth_residual_examples.png", "7_05_upsilon_data_vs_w3.png"]:
    im = Image.open(base + "\\" + name).convert("L")
    a = np.array(im)
    ink = a < 250
    ys, xs = np.where(ink)
    print(name, im.size, "ink bbox x", xs.min(), xs.max(), "y", ys.min(), ys.max())
im = Image.open(base + r"\3_01_truth_residual_examples.png")
w, h = im.size
im.crop((int(0.10*w), int(0.03*h), int(0.42*w), int(0.34*h))).resize((980, 640)).save(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\_c31a.png")
im2 = Image.open(base + r"\7_05_upsilon_data_vs_w3.png")
im2.crop((0, int(0.85*h), w, h)).save(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch\_c705b.png")
print("saved")
