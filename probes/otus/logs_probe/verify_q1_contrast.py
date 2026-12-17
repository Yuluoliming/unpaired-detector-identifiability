import sys
import numpy as np
sys.path.insert(0, r"scripts_bench")
import bench_common as bc

rng = np.random.default_rng(12345)

def swd(a, b, n_proj, rng):
    # exact sliced-W1 with shared random projections, equal counts (subsample larger)
    n = min(len(a), len(b))
    if len(a) != n: a = a[rng.choice(len(a), n, replace=False)]
    if len(b) != n: b = b[rng.choice(len(b), n, replace=False)]
    proj = rng.normal(size=(a.shape[1], n_proj))
    proj /= np.linalg.norm(proj, axis=0, keepdims=True)
    pa = a @ proj; pb = b @ proj
    pa.sort(axis=0); pb.sort(axis=0)
    return float(np.mean(np.abs(pa - pb)))

def card_decode(truth, rng):
    # apply the declared per-muon log-pT smearing to each muon
    out = truth.copy()
    pt = bc.muon_pt(truth); eta = np.abs(bc.muon_eta(truth))
    s = bc.card_sigma_logpt(np.concatenate([eta[:,0], eta[:,1]]), np.concatenate([pt[:,0], pt[:,1]]))
    s = s.reshape(-1, 2)
    for mu, sl in ((0, slice(0,3)), (1, slice(4,7))):
        factor = np.exp(rng.normal(0.0, s[:, mu]) - 0.5*s[:,mu]**2)
        out[:, sl] = truth[:, sl]*factor[:,None]
        out[:, mu*4+3] = np.sqrt((out[:, sl]**2).sum(axis=1) + bc.MUON_MASS_GEV**2)
    return out

splits = bc.load_splits("jpsi")
truth_all = splits["train"]["truth"]; reco_all = splits["train"]["reco"]
sc = bc.Standardizer.fit_pooled(truth_all, reco_all)
truth = sc.transform(truth_all); reco = sc.transform(reco_all)

for n_events in (1024, 2048, 4096, 6112):
    z = truth[:n_events]; x = reco[:n_events]
    for n_proj in (128, 512):
        ident_enc = swd(x, z, n_proj, rng)
        ident_dec = swd(z, x, n_proj, rng)
        card_z = sc.transform(card_decode(truth_all[:n_events], rng))
        card_dec = swd(card_z, x, n_proj, rng)
        scramble_z = sc.transform(card_decode(truth_all[1:n_events+1], rng))
        scr_dec = swd(scramble_z, x, n_proj, rng)
        # two-independent-sample floor for one term
        half = n_events//2
        floor = swd(x[:half], x[half:2*half], n_proj, rng)
        print(f"N={n_events:5d} P={n_proj:4d}  identity={ident_enc+ident_dec:.4f}  card={ident_enc+card_dec:.4f}  "
              f"scrambled={ident_enc+scr_dec:.4f}  contrast(identity-card)={ident_dec-card_dec:+.5f}  floor1={floor:.4f}")
