import time, os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import uproot, numpy as np, awkward as ak

p = "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root"
want = ["run", "nMuon", "PV_npvs", "MET_pt", "MET_phi",
        "Muon_pt", "Muon_eta", "Muon_phi", "Muon_dxy", "Muon_dxyErr",
        "Muon_dz", "Muon_dzErr", "Muon_pfRelIso04_all", "Muon_charge"]
f = uproot.open(p)
t = f["Events"]
t0 = time.time()
a = t.arrays(want, entry_start=0, entry_stop=1000000, library="ak")
t1 = time.time()
print("read 1M ak: %.2fs (%.0f ev/s)" % (t1 - t0, 1e6 / (t1 - t0)))
nmu = ak.to_numpy(a["nMuon"])
print("nMuon", nmu.dtype, nmu[:5])
pt = a["Muon_pt"]
t0 = time.time()
cnt = ak.to_numpy(ak.num(pt, axis=1))
flat = ak.to_numpy(ak.flatten(pt, axis=1))
t1 = time.time()
print("flatten %.2fs" % (t1 - t0), flat.dtype, flat.shape, cnt.sum(), "counts==nmu", bool(np.all(cnt == nmu)))
# timing of the remaining branches
t0 = time.time()
for k in want[5:]:
    ak.to_numpy(ak.flatten(a[k], axis=1))
print("all jagged flat: %.2fs" % (time.time() - t0))
