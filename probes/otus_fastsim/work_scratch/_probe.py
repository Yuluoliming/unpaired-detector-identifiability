import numpy as np
from otus_fastsim.anchors import cells as cellgrid
import sys
sys.path.insert(0, "C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/unit")
from test_closure_embedchain import _synthetic
pt1, eta1, phi1, pt2, eta2, phi2 = _synthetic(n=500)
g = cellgrid.assign(pt1, eta1, pt2, eta2)
print("valid", g["valid"].sum(), "n", pt1.size)
print("pbar range", g["pbar_t"].min(), g["pbar_t"].max())
print("abseta range", g["abseta_bar"].min(), g["abseta_bar"].max())
print("pt1 range", pt1.min(), pt1.max(), "pt2", pt2.min(), pt2.max())
