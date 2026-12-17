import json, numpy as np
d=json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\results\ml\analytic_jacobian.json"))
cells=[c for c in d["cells"] if c["usable"]]
J=np.array([c["J_analytic"] for c in cells])
w=np.array([c["w_analytic_MeV"] for c in cells])
rel=np.array([c["err_meas_pct"] for c in cells])/100.0
th=np.array(d["theta_truth"]) if "theta_truth" in d else np.array([0.0090,3.3e-4,3.0e-4,1.0e-4])
print("n",len(cells),"w",w[:3],"rel",rel[:3],"th",th)
E=J*th/w[:,None]
F=np.zeros((4,4))
for e,r in zip(E,rel):
    F += np.outer(e,e)/(r*r)
cov=np.linalg.pinv(F)
print("marg",np.sqrt(np.diag(cov))*100)
print("stored",d["fisher_subsets"]["analytic_theta0|19_usable|measured"].get("marginal_pct"))
print("keys",list(d["fisher_subsets"]["analytic_theta0|19_usable|measured"].keys()))
