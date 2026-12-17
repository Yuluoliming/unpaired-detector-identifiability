
import sys, time, json, warnings
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src\dimuon_anchor_release")
sys.path.insert(0, str(ROOT / "src"))

from dimuon_anchor import RESONANCES, kin_from_muons, rebuild_at_mass_4vec
from dimuon_anchor import measure_anchor
from dimuon_anchor.fastsim import pair_observables
from dimuon_anchor.api import load_response

man = json.loads((ROOT / "data/fixture/manifest.json").read_text())
z = np.load(ROOT / "data/fixture/part-0000.npz")
print("pairs", z["m"].size, "manifest n_pairs", man["n_pairs"])

PT_EDGES = measure_anchor.PT_EDGES
ETA_EDGES = measure_anchor.ETA_EDGES
spec = {"fit": measure_anchor.REGIONS["jpsi"]["fit"], "sb": measure_anchor.REGIONS["jpsi"]["sb"]}

m = z["m"]; pt1 = z["pt1"].astype(float); eta1 = z["eta1"].astype(float); phi1 = z["phi1"].astype(float)
pt2 = z["pt2"].astype(float); eta2 = z["eta2"].astype(float); phi2 = z["phi2"].astype(float)
sel = (m >= 2.55) & (m < 3.50)
print("jpsi window pairs", sel.sum())

abseta = 0.5 * (np.abs(eta1) + np.abs(eta2)); apt = 0.5 * (pt1 + pt2)
ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, len(ETA_EDGES) - 2)
ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, len(PT_EDGES) - 2)
print("cell hist shape", (ETA_EDGES.size - 1, PT_EDGES.size - 1))

counts = {}
for i in range(ETA_EDGES.size - 1):
    for j in range(PT_EDGES.size - 1):
        counts[(i, j)] = int(np.count_nonzero(sel & (ie == i) & (ip == j)))
top = sorted(counts.items(), key=lambda kv: -kv[1])[:4]
print("top cells", top)

edges = np.arange(2.55, 3.60 + 1e-9, 0.005)
centers = 0.5 * (edges[:-1] + edges[1:])
pdg = RESONANCES["jpsi"].mass
print("PDG J/psi mass", pdg)

resp = load_response(device="cpu")
print("loaded", resp.n_components, resp.scale_ladder, resp.has_common_mode, resp.ckpt_sha256[:12])
rng = np.random.default_rng(7)
m0 = pdg

rows = []
t0 = time.time()
for (i, j), ncell in top:
    mask = sel & (ie == i) & (ip == j)
    md = m[mask]
    hd, _ = np.histogram(md, bins=edges)
    fd = measure_anchor.fit_slice(hd, centers, spec, pdg=pdg)
    if fd.get("fit") is None:
        print("data fit failed", (i, j)); continue
    # sample: rebuild truth at exact mass
    a1, e1, f1 = pt1[mask], eta1[mask], phi1[mask]
    a2, e2, f2 = pt2[mask], eta2[mask], phi2[mask]
    mu1, mu2 = rebuild_at_mass_4vec(a1, e1, f1, a2, e2, f2, m0)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s1 = resp.sample(k1["pt"], k1["eta"], k1["phi"], +1, rng=rng)
        s2 = resp.sample(k2["pt"], k2["eta"], k2["phi"], -1, rng=rng)
    dom = s1["in_domain"] & s2["in_domain"]
    ms = pair_observables(s1["reco_pt"][dom], s1["reco_eta"][dom], s1["reco_phi"][dom],
                          s2["reco_pt"][dom], s2["reco_eta"][dom], s2["reco_phi"][dom])["m"]
    hs, _ = np.histogram(ms, bins=edges)
    fs = measure_anchor.fit_slice(hs, centers, spec, pdg=pdg)
    rows.append(dict(cell=(i, j), n_cell=ncell, n_used=int(mask.sum()), n_sim=int(dom.sum()),
                     sig_data=fd["fit"]["sigma"], sig_sim=fs["fit"]["sigma"],
                     ratio=fs["fit"]["sigma"]/fd["fit"]["sigma"],
                     mu_data=fd["fit"]["mu"], mu_sim=fs["fit"]["mu"]))
    print(rows[-1])
print("elapsed", time.time() - t0)
for r in rows:
    print(f"cell eta{i} pt{j} n{r['n_used']} sig_data={r['sig_data']*1e3:.2f} MeV sig_sim={r['sig_sim']*1e3:.2f} ratio={r['ratio']:.3f}")

