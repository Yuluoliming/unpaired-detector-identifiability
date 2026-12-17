import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_fastsim','repo','src'))
from otus_fastsim.anchors import cells as cg, fit as af
import inspect
print(inspect.signature(af.fit_upsilon_joint))
src = inspect.getsource(af.fit_upsilon_joint)
print(src[:3000])