"""Reduce one ROOT file to a small pair table (exactly two muons, both pT>3.5, |eta|<2.4,
60<m<120, opposite AND same sign kept with a flag). CPU only.
PREDICTIONS (written by the requester before any run, verbatim):
PE-a: TauPlusX (B+C, tag-lite, Z window, any of the three bits) has between 3e5 and 3e6 tag-probe pairs (probability 0.6).
PE-b: in TauPlusX the share of non-Global probes is the same for the two charges within 0.3 % absolute in every (pT bin, |eta| class) that has more than 2e4 probes (0.6).
PE-c: the double ratio DR is within 1 % of 1 in every bin with probe pT >= 30 GeV and |eta| < 2.1 that has more than 2e4 probes in both datasets (0.7).
PE-d: DR deviates from 1 by more than 1 % (and by more than 2 of its errors) in at least one bin with probe pT < 20 GeV or |eta| >= 2.1 (0.5).
usage: ca_reduce.py <name> <root path> <nmax or 0> <outdir>
Probe; one implementation; sandbox numbers."""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, uproot, awkward as ak

name, path, nmax, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
os.makedirs(outdir, exist_ok=True)
MU = 0.1056583745
HLT = ["HLT_IsoMu24_eta2p1", "HLT_IsoMu24", "HLT_IsoMu17_eta2p1_LooseIsoPFTau20"]
tree = uproot.open(path)["Events"]
keys = set(tree.keys())
has_tight = "Muon_tightId" in keys
has_hlt = HLT[0] in keys
mb = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dz", "Muon_pfRelIso04_all"]
if has_tight:
    mb.append("Muon_tightId")
br = ["nMuon"] + mb + (HLT if has_hlt else [])
tot = tree.num_entries if nmax == 0 else min(nmax, tree.num_entries)
cnt = dict(events=0, nmu2=0, kin=0, os_kin=0, ss_kin=0, mass60_120=0)
out = {}
def add(k, v): out.setdefault(k, []).append(v)

for ch in tree.iterate(br, step_size=400000, entry_stop=tot, library="ak"):
    n = len(ch); cnt["events"] += n
    m2 = ak.to_numpy(ch["nMuon"] == 2)
    cnt["nmu2"] += int(m2.sum())
    s = ch[m2]
    if len(s) == 0: continue
    def g(b, dt):
        return ak.to_numpy(ak.flatten(s[b])).astype(dt).reshape(-1, 2)
    pt = g("Muon_pt", np.float64); eta = g("Muon_eta", np.float64); phi = g("Muon_phi", np.float64)
    q = g("Muon_charge", np.int8)
    ok = (pt > 3.5).all(1) & (np.abs(eta) < 2.4).all(1)
    cnt["kin"] += int(ok.sum())
    px = pt * np.cos(phi); py = pt * np.sin(phi); pz = pt * np.sinh(eta)
    E = np.sqrt(px**2 + py**2 + pz**2 + MU**2)
    m = np.sqrt(np.maximum(E.sum(1)**2 - px.sum(1)**2 - py.sum(1)**2 - pz.sum(1)**2, 0))
    os_ = q[:, 0] * q[:, 1] < 0
    cnt["os_kin"] += int((ok & os_).sum()); cnt["ss_kin"] += int((ok & ~os_ & (q[:, 0] == q[:, 1])).sum())
    sel = ok & (m > 60) & (m < 120) & (q[:, 0] * q[:, 1] != 0)
    cnt["mass60_120"] += int(sel.sum())
    idx = np.where(sel)[0]
    add("m", m[idx].astype(np.float32)); add("os", os_[idx])
    for i in (0, 1):
        add("pt%d" % (i+1), pt[idx, i].astype(np.float32)); add("eta%d" % (i+1), eta[idx, i].astype(np.float32))
        add("q%d" % (i+1), q[idx, i])
    for b, k in (("Muon_dxy", "dxy"), ("Muon_dz", "dz"), ("Muon_pfRelIso04_all", "iso")):
        a = g(b, np.float32)
        for i in (0, 1): add("%s%d" % (k, i+1), a[idx, i])
    if has_tight:
        a = g("Muon_tightId", np.int8)
        for i in (0, 1): add("tight%d" % (i+1), a[idx, i])
    if has_hlt:
        for h in HLT:
            add(h, ak.to_numpy(s[h])[idx].astype(np.int8))
res = {k: np.concatenate(v) for k, v in out.items()}
np.savez(os.path.join(outdir, name + ".npz"), **res)
json.dump(dict(name=name, path=path, entries_read=tot, has_tight=has_tight, has_hlt=has_hlt, counts=cnt,
               n_rows=int(len(res["m"]))), open(os.path.join(outdir, name + "_reduce.json"), "w"), indent=1)
print(name, cnt, len(res["m"]))
