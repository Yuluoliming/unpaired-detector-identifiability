import numpy as np, uproot, awkward as ak
p = r"D:\otus_program_data\otus_fastsim\data_inventory\samples\GluGluToHToTauTau.root"
f = uproot.open(p); t = f["Events"]
pt = t["Muon_pt"].array(library="ak"); eta = t["Muon_eta"].array(library="ak")
g = t["Muon_genPartIdx"].array(library="ak")
m = g >= 0
pts = ak.to_numpy(ak.flatten(pt[m], axis=1)).astype(np.float64)
ets = np.abs(ak.to_numpy(ak.flatten(eta[m], axis=1)).astype(np.float64))
print("n mu genmatched", len(pts))
print("pt min/max", pts.min(), pts.max())
print("abseta min/max", ets.min(), ets.max())
big = np.sort(pts)[-5:]
print("top5 pt", big)
i = np.argsort(pts)[-3:]
print("their eta", ets[i])
print("count pt>1000", int((pts>1000).sum()), "pt>1e5", int((pts>1e5).sum()))
