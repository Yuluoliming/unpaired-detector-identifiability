import numpy as np, os, sys, inspect
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_fastsim','repo','src'))
from otus_fastsim.anchors import cells as cg, fit as af
print(inspect.getsource(af.fit_upsilon_joint)[:3000])