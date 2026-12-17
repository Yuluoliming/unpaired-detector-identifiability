
import json, numpy as np
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json"))
cells=[c for c in d["cells"] if c["usable"]]
meas=np.array([c["sigma_meas_GeV"] for c in cells]); mu=np.array([c["mu_GeV"] for c in cells])
p=np.array([c["predictions"]["toy_paper"]["sigma_m_GeV"] for c in cells])
print("mu range",mu.min(),mu.max())
print("pearson abs",np.corrcoef(p,meas)[0,1])
print("pearson rel",np.corrcoef(p/mu,meas/mu)[0,1])
print("spearman rel",__import__('scipy').stats.spearmanr(p/mu,meas/mu).statistic)
