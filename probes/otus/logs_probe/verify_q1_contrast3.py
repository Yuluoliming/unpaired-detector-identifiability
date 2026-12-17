import sys
import numpy as np
sys.path.insert(0, r"scripts_bench")
import bench_common as bc
rng = np.random.default_rng(11)

def swd(a, b, n_proj, gen):
    proj = gen.normal(size=(a.shape[1], n_proj)); proj /= np.linalg.norm(proj, axis=0, keepdims=True)
    pa = np.sort(a @ proj, axis=0); pb = np.sort(b @ proj, axis=0)
    return float(np.mean(np.abs(pa - pb)))

def card_decode(truth, gen):
    out = truth.copy()
    pt = bc.muon_pt(truth); eta = np.abs(bc.muon_eta(truth))
    s = bc.card_sigma_logpt(np.concatenate([eta[:,0], eta[:,1]]), np.concatenate([pt[:,0], pt[:,1]])).reshape(-1,2)
    for mu, sl in ((0, slice(0,3)), (1, slice(4,7))):
        z = gen.normal(0.0, s[:,mu])
        out[:, sl] = truth[:, sl]*np.exp(z - 0.5*s[:,mu]**2)[:,None]
        out[:, mu*4+3] = np.sqrt((out[:, sl]**2).sum(axis=1) + bc.MUON_MASS_GEV**2)
    return out

splits = bc.load_splits("jpsi")
truth_all = splits["train"]["truth"]; reco_all = splits["train"]["reco"]
sc = bc.Standardizer.fit_pooled(truth_all, reco_all)
truth = sc.transform(truth_all); reco = sc.transform(reco_all)

for m in (1024, 2048, 3061):
    for n_proj in (128, 512):
        vals = {"id": [], "card": [], "floor": [], "id_paired": []}
        for rep in range(8):
            gen = np.random.default_rng(1000*rep + 17)
            ti = gen.choice(len(truth), m, replace=False); tj = gen.choice(len(truth), m, replace=False)
            xi = gen.choice(len(reco), m, replace=False); xj = gen.choice(len(reco), m, replace=False)
            z_i, z_j, x_i, x_j = truth[ti], truth[tj], reco[xi], reco[xj]
            vals["id"].append(swd(z_i, x_i, n_proj, gen))
            vals["card"].append(swd(sc.transform(card_decode(truth_all[tj], gen)), x_i, n_proj, gen))
            vals["floor"].append(swd(x_i, x_j, n_proj, gen))
            n = min(len(z_i), len(x_i))
        for k in vals:
            a = np.array(vals[k]); print(f"m={m:5d} P={n_proj:4d} {k:9s} {a.mean():.4f} +/- {a.std(ddof=1)/np.sqrt(len(a)):.4f}", end="   ")
        a=np.array(vals["id"]); b=np.array(vals["card"])
        print(f"contrast(id-card) {np.mean(a-b):+.4f} +/- {np.std(a-b,ddof=1)/np.sqrt(len(a)):.4f}")
