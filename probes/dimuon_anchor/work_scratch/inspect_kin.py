import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT / "code"))
from ml.fit_anchors_v2 import load_kinematics, HISTS, RESONANCES
from ml.fastsim import pair_observables
from otus_core import rebuild_at_mass_4vec, kin_from_muons

z = np.load(ROOT / "D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz")
out = {}
rng = np.random.default_rng(7)
for reg in ("jpsi", "psi2s", "ups1s"):
    edges = np.load(HISTS)[f"m_edges_{reg}"]
    kin = load_kinematics(float(edges[0]), float(edges[-1]))
    n = len(kin["pt1"])
    take = rng.choice(n, size=min(200000, n), replace=False)
    obs = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                           kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
    mu1, mu2 = rebuild_at_mass_4vec(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                                    kin["pt2"][take], kin["eta2"][take], kin["phi2"][take],
                                    RESONANCES[reg].mass)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    tru = pair_observables(k1["pt"], k1["eta"], k1["phi"], k2["pt"], k2["eta"], k2["phi"])
    pm = z[f"{reg}__pt"].astype(np.float64)
    out[reg] = {
        "n_data_loaded": int(n), "n_sample": int(take.size),
        "data_pt_q": np.percentile(obs["pt"], [5, 50, 95]).tolist(),
        "truth_pt_q": np.percentile(tru["pt"], [5, 50, 95]).tolist(),
        "prior_pt_q": np.percentile(pm, [5, 50, 95]).tolist(),
        "truth_mass_min": float(tru["m"].min()), "truth_mass_max": float(tru["m"].max()),
        "truth_mass_std": float(tru["m"].std()),
        "pt_truth_over_data_med": float(np.median(tru["pt"] / obs["pt"])),
        "pt_prior_over_data_med": float(np.median(pm) / np.median(obs["pt"])),
        "prior_mass_std_MeV": float(z[f"{reg}__m"].std() * 1000),
        "prior_mass_range_MeV": float((z[f"{reg}__m"].max() - z[f"{reg}__m"].min()) * 1000),
    }
    print(reg, json.dumps(out[reg], indent=1))
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/truth_vs_cms_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
