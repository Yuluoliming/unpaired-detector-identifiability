import time, os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import uproot, numpy as np

for p in ["D:/cms_opendata/12365/Run2012B_DoubleMuParked.root",
          "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"]:
    t0 = time.time()
    f = uproot.open(p)
    t = f["Events"]
    print(p, "entries", t.num_entries, "open+load %.2fs" % (time.time() - t0))
    br = []
    for k in t.keys():
        try:
            b = t[k]
            br.append((k, str(b.interpretation), b.typename))
        except Exception as e:
            br.append((k, "ERR", str(e)))
    for x in br:
        print("   ", x)
    want = ["run", "nMuon", "PV_npvs", "MET_pt", "MET_phi",
            "Muon_pt", "Muon_eta", "Muon_phi", "Muon_dxy", "Muon_dxyErr",
            "Muon_dz", "Muon_dzErr", "Muon_pfRelIso04_all", "Muon_charge"]
    t0 = time.time()
    a = t.arrays(want, entry_start=0, entry_stop=200000, library="np")
    dt = time.time() - t0
    print("   read 200k: %.2fs  (%.0f ev/s)" % (dt, 200000 / dt))
    for k, v in a.items():
        print("      ", k, type(v).__name__, getattr(v, "dtype", None), getattr(v, "shape", None))
    n = a["nMuon"]
    print("   nMuon dtype", n.dtype, "two-muon events among 200k:", int((n == 2).sum()))
    f.close()
