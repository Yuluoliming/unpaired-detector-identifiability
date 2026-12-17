import sys
import numpy as np
sys.path.insert(0, r"scripts_bench")
import bench_common as bc
rng = np.random.default_rng(7)

def swd(a, b, n_proj, rng):
    n = min(len(a), len(b))
    proj = rng.normal(size=(a.shape[1], n_proj)); proj /= np.linalg.norm(proj, axis=0, keepdims=True)
    pa = np.sort(a @ proj, axis=0); pb = np.sort(b @ proj, axis=0)
    return float(np.mean(np.abs(pa - pb)))

def card_decode(truth, rng):
    out = truth.copy()
    pt = bc.muon_pt(truth); eta = np.abs(bc.muon_eta(truth))
    s = bc.card_sigma_logpt(np.concatenate([eta[:,0], eta[:,1]]), np.concatenate([pt[:,0], pt[:,1]])).reshape(-1, 2)
    for mu, sl in ((0, slice(0,3)), (1, slice(4,7))):
        factor = np.exp(rng.normal(0.0, s[:, mu]) - 0.5*s[:,mu]**2)
        out[:, sl] = truth[:, sl]*factor[:,None]
        out[:, mu*4+3] = np.sqrt((out[:, sl]**2).sum(axis=1) + bc.MUON_MASS_GEV**2)
    return out

splits = bc.load_splits("jpsi")
truth_all = splits["train"]["truth"]; reco_all = splits["train"]["reco"]
sc = bc.Standardizer.fit_pooled(truth_all, reco_all)
truth = sc.transform(truth_all); reco = sc.transform(reco_all)

def independent_parts(n, rng):
    order = rng.permutation(len(truth))
    idx = order[:n]
    truth_a = truth[idx]
    # independent reco sample: a disjoint set of rows
    reco_b = reco[order[n:2*n]]
    return truth_a, reco_b

for n_events in (1024, 2048, 4096, 6112):
    for n_proj in (128, 512):
        # average over 4 independent splits to beat down split noise
        ident, card, scr, floor = [], [], [], []
        for rep in range(4):
            z, x = independent_parts(n_events//2, rng)
            ident.append(swd(x, z, n_proj, rng) + swd(z, x, n_proj, rng))
            card.append(swd(x, z, n_proj, rng) + swd(sc.transform(card_decode(truth_all[np.random.default_rng(rep).choice(len(truth_all), len(z), replace=False)], rng)), x, n_proj, rng))
            scr.append(swd(x, z, n_proj, rng) + swd(sc.transform(card_decode(truth_all[np.random.default_rng(rep+100).choice(len(truth_all), len(z), replace=False)], rng)), x, n_proj, rng))
            floor.append(2*swd(x[:len(x)//2], x[len(x)//2:], n_proj, rng))
        print(f"N={n_events:5d} P={n_proj:4d} identity={np.mean(ident):.4f} card={np.mean(card):.4f} floor={np.mean(floor):.4f} contrast={np.mean(ident)-np.mean(card):+.5f}")
