import sys, json; sys.path.insert(0,'code')
import numpy as np, torch
from ml.fastsim import FastSimulator

sim = FastSimulator("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v7.pt", device="cpu", seed=7)
eta = 0.3
pt_grid = np.array([3.5,5,8,12,18,25,35,45,60,80,100.0])
print("Single-muon response predicted by the delivered model (v7), eta = %.1f" % eta)
print(f"{'pT [GeV]':>9} {'sd(a)/a [%]':>12} {'sd(deta)':>10} {'sd(dphi) [mrad]':>16}")
rows=[]
rng = np.random.default_rng(3)
for pt in pt_grid:
    n = 40000
    p = np.full(n, pt); e = np.full(n, eta); ph = rng.uniform(-3.14,3.14,n); q = np.ones(n)
    abc, _ = sim.model.sample(torch.log(torch.tensor(p, dtype=torch.float32)),
                              torch.tensor(e, dtype=torch.float32),
                              torch.tensor(q, dtype=torch.float32))
    abc = abc.detach().cpu().numpy()
    a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
    # core width (central 68%) of the multiplicative momentum error
    sa = 1.4826*np.median(np.abs(a-np.median(a)))*100
    sb = 1.4826*np.median(np.abs(b-np.median(b)))
    sc = 1.4826*np.median(np.abs(c-np.median(c)))*1000
    rows.append({"pt":float(pt),"sd_a_pct":float(sa),"sd_deta":float(sb),"sd_dphi_mrad":float(sc)})
    print(f"{pt:9.1f} {sa:12.3f} {sb:10.5f} {sc:16.2f}")
print()
vals=[r["sd_a_pct"] for r in rows]
print("trend of sd(a):", "  ".join(f"{v:.2f}" for v in vals))
print("minimum at pT =", rows[int(np.argmin(vals))]["pt"], "GeV")
print()
print("anchor coverage: J/psi muons have median pT 12.7 GeV, 1.26% above 40 GeV")
print("the Z's muons sit at 27-49 GeV -- exactly where this curve turns over")
json.dump({"eta":eta,"scan":rows}, open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/response_vs_pt.json","w"), indent=1)
print("\nwrote results/ml/response_vs_pt.json")
