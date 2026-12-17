
import numpy as np
p = "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/12354_TTbar/part-0000.npz"
d = np.load(p)
m = d["pass_dxy"].astype(bool)
g = d["gen_phi"].astype(np.float64); r = d["reco_phi"].astype(np.float64)
dphi = (r - g + np.pi) % (2*np.pi) - np.pi
x = dphi[m]
print("12354 cutB N", x.size)
print("mean %.3g std %.3g med %.3g q16 %.3g q84 %.3g" % (x.mean(), x.std(), np.median(x), *np.percentile(x,[16,84])))
print("frac |dphi|>0.01", float((np.abs(x)>0.01).mean()), ">0.1", float((np.abs(x)>0.1).mean()))
c = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val.npz")
y = c["truth_d_phi"][:200000]
print("12353 val d_phi (first 200k) mean %.3g std %.3g med %.3g frac>0.01 %.4g" % (y.mean(), y.std(), np.median(y), float((np.abs(y)>0.01).mean())))
# robust: KS between 12354 sample and 12353 sample (subsample)
from scipy.stats import ks_2samp
rng = np.random.default_rng(20261106)
print("ks 12354 vs 12353(d_phi)", ks_2samp(x, y).statistic)
qa = np.percentile(x,[0.5,1,5,50,95,99,99.5]); qb = np.percentile(y,[0.5,1,5,50,95,99,99.5])
print("q 12354", np.array2string(qa, precision=5)); print("q 12353", np.array2string(qb, precision=5))
