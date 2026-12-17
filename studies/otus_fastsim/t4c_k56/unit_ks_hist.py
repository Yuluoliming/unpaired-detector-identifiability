
import sys, os
sys.path.insert(0, os.path.abspath("code"))
import numpy as np
from scipy import stats
import t4c_k6_common as K

rng = np.random.default_rng(7)
for trial in range(5):
    x = rng.normal(0, 1, 137)
    y = rng.normal(0.3, 1.2, 211)
    d = K.weighted_ks(x, np.ones_like(x), y, np.ones_like(y))
    ref = stats.ks_2samp(x, y)
    print("D", d["D"], ref.statistic, "diff", d["D"] - ref.statistic,
          "p", d["p_value"], ref.pvalue)

# weighted histogram vs numpy
from t4b_g4_common import REGIONS
spec = REGIONS["jpsi"]
v = rng.uniform(2.4, 3.7, 10000)
w = rng.uniform(0.1, 2.0, 10000)
h, sw2 = K.hist_w(v, w, spec)
h2, _ = np.histogram(v, bins=spec["m_edges"], weights=w)
print("hist max diff", np.max(np.abs(h - h2)), "sum", h.sum(), w.sum())
print("sw2 ok", np.allclose(sw2, np.histogram(v, bins=spec["m_edges"], weights=w*w)[0]))
