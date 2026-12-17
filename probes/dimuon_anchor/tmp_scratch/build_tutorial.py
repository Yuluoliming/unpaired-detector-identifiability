
"""Build release_src/notebooks/tutorial.ipynb (run with py -3.10)."""
from pathlib import Path
import nbformat as nbf

NB = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\release_src") / "notebooks" / "tutorial.ipynb"
BT = chr(96)

def bt(text):
    return text.replace("~BT~", BT).strip("\n")

cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(bt(text)))

def code(text):
    cells.append(nbf.v4.new_code_cell(bt(text)))

md(r"""
# dimuon_anchor tutorial: from data to sampled widths

This notebook walks through the public interface of the ~BT~dimuon_anchor~BT~ release:

1. read the shipped fixture (~BT~data/fixture/~BT~);
2. fit the J/psi anchor lineshape in a few ~BT~(abs(eta), pT)~BT~ cells with the same estimator the pipeline uses;
3. load the delivered response model (~BT~models/response_v26.pt~BT~);
4. sample the detector response for the same pairs and rebuild the dimuon mass;
5. compare the simulated and measured widths.

The fixture is a stratified subsample generated for smoke tests and tutorials, **not** a physics result: the same cells in ~BT~data/anchors_jpsi_v1.csv~BT~ come from the full dataset. The notebook runs on CPU in a couple of minutes.
""")

code(r"""
from pathlib import Path
import json
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# Find the repository root by walking up from the notebook directory.
ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists():
    if ROOT.parent == ROOT:
        raise RuntimeError("start the notebook from inside the dimuon_anchor repository")
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

import dimuon_anchor
from dimuon_anchor import RESONANCES, kin_from_muons, rebuild_at_mass_4vec
from dimuon_anchor import measure_anchor
from dimuon_anchor.api import load_response
from dimuon_anchor.fastsim import pair_observables
from dimuon_anchor.neural_response import soft_core_sigma

print("repository root:", ROOT)
print("numpy", np.__version__, "| pandas", pd.__version__, "| torch", torch.__version__)
""")

md(r"""
## 1. Read the fixture

~BT~data/fixture/manifest.json~BT~ describes the shard(s): storage windows, pair counts, and the schema. ~BT~m~BT~ is the reconstructed dimuon mass of the pair; the muon four-momenta are stored as ~BT~pt1, eta1, phi1, q1, pt2, eta2, phi2, q2~BT~.
""")

code(r"""
fixture_dir = ROOT / "data" / "fixture"
manifest = json.loads((fixture_dir / "manifest.json").read_text())
shards = sorted(fixture_dir.glob("part-*.npz"))
if not shards:
    raise FileNotFoundError(f"no fixture part-*.npz under {fixture_dir}")

columns = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m")
pairs = {}
for shard in shards:
    with np.load(shard) as npz:
        for key in columns:
            pairs.setdefault(key, []).append(np.asarray(npz[key]))
pairs = {key: np.concatenate(value) for key, value in pairs.items()}

jpsi_window = manifest["windows"]["jpsi"]
m = pairs["m"]
in_jpsi = (m >= jpsi_window["m_lo"]) & (m < jpsi_window["m_hi"])
print(f"{manifest['name']}: {manifest['n_pairs']:,} pairs in {len(shards)} shard(s)")
print("J/psi storage window:", jpsi_window["m_lo"], "-", jpsi_window["m_hi"], "GeV |",
      f"{in_jpsi.sum():,} pairs selected")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(m[in_jpsi], bins=150, histtype="step", color="C0")
ax.set_xlabel("m(mu mu) [GeV]")
ax.set_ylabel("pairs / bin")
ax.set_title("fixture: J/psi window")
plt.show()
""")

md(r"""
## 2. Fit anchor widths in a few cells

The anchor product bins pairs by the average muon kinematics, ~BT~abs(eta) = (abs(eta1) + abs(eta2)) / 2~BT~ and ~BT~pT = (pT1 + pT2) / 2~BT~, using ~BT~measure_anchor.ETA_EDGES~BT~ / ~BT~PT_EDGES~BT~. In each cell the lineshape is a Gaussian core on a quadratic background, fitted inside the fit window with the sidebands declared in ~BT~measure_anchor.REGIONS["jpsi"]~BT~ - the same estimator behind ~BT~data/anchors_jpsi_v1.csv~BT~.
""")

code(r"""
eta_edges = measure_anchor.ETA_EDGES
pt_edges = measure_anchor.PT_EDGES
abseta = 0.5 * (np.abs(pairs["eta1"]) + np.abs(pairs["eta2"]))
apt = 0.5 * (pairs["pt1"] + pairs["pt2"])
ieta = np.clip(np.searchsorted(eta_edges, abseta, side="right") - 1, 0, len(eta_edges) - 2)
ipt = np.clip(np.searchsorted(pt_edges, apt, side="right") - 1, 0, len(pt_edges) - 2)

cells = pd.crosstab(pd.Series(ieta[in_jpsi], name="ieta"), pd.Series(ipt[in_jpsi], name="ipt"))
print("pairs per (ieta, ipt) cell in the J/psi window:")
display(cells)

candidates = cells.stack()
candidates = candidates[candidates >= 2000].sort_values(ascending=False)
top_cells = [tuple(index) for index in candidates.index[:8]]
print(len(top_cells), "cells with >= 2000 pairs, largest first:", top_cells)
""")

code(r"""
region = measure_anchor.REGIONS["jpsi"]
edges = np.arange(region["m_edges"][0], region["m_edges"][-1] + 1e-9, 0.005)  # 5 MeV bins
centers = 0.5 * (edges[:-1] + edges[1:])
pdg_mass = RESONANCES["jpsi"].mass

rows = []
for ci, cj in top_cells:
    mask = in_jpsi & (ieta == ci) & (ipt == cj)
    counts, _ = np.histogram(m[mask], bins=edges)
    fit = measure_anchor.fit_slice(counts, centers, region, pdg=pdg_mass)["fit"]
    rows.append({"ieta": ci, "ipt": cj, "n_pairs": int(mask.sum()),
                 "sigma_MeV": fit["sigma"] * 1e3, "sigma_err_MeV": fit["sigma_err"] * 1e3,
                 "mu_MeV": fit["mu"] * 1e3})
anchors = pd.DataFrame(rows).set_index(["ieta", "ipt"])
display(anchors.round(3))

shipped = pd.read_csv(ROOT / "data" / "anchors_jpsi_v1.csv").set_index(["ieta", "ipt"])
comparison = anchors.join(shipped["sigma_MeV"].rename("sigma_csv_MeV"))
comparison["ratio"] = comparison["sigma_MeV"] / comparison["sigma_csv_MeV"]
print("fixture anchor vs the full-dataset anchor product:")
display(comparison.round(3))
""")

md(r"""
## 3. Load the response model

~BT~load_response()~BT~ reads ~BT~models/response_v26.pt~BT~ (the same checkpoint whose ONNX export ships as ~BT~models/response_v26.onnx~BT~). The model is a per-muon residual model: for each muon it returns a Gaussian-mixture residual in ~BT~a = pT_reco / pT_true - 1~BT~, ~BT~b = eta_reco - eta_true~BT~, ~BT~c = phi_reco - phi_true~BT~.
""")

code(r"""
model = load_response(device="cpu")
print("checkpoint sha256:", model.ckpt_sha256)
print("components:", model.n_components, "| scale ladder:", model.scale_ladder,
      "| common mode:", model.has_common_mode)

example = model.params(np.array([4.0, 10.0, 40.0]), np.array([0.0, 1.0, 2.3]), np.array([1, -1, 1]))
print("core sigma (a, b, c) for three example muons:")
print(np.round(example["core_sigma"], 4))
""")

md(r"""
## 4. Sample the detector response

The model only knows about single muons, so pairs are rebuilt at the PDG J/psi mass first (~BT~rebuild_at_mass_4vec~BT~ keeps the rest-frame decay angles), then both muons are sampled with a seeded generator. Out-of-domain muons (outside 3.5 <= pT <= 40 GeV or abs(eta) <= 2.4) are dropped, and the pair mass is rebuilt with the same two-body formulas used by the pipeline (~BT~pair_observables~BT~).
""")

code(r"""
def truth_pair(mask):
    # Rebuild the selected pairs at the PDG mass, keeping their decay angles.
    mu1, mu2 = rebuild_at_mass_4vec(
        pairs["pt1"][mask], pairs["eta1"][mask], pairs["phi1"][mask],
        pairs["pt2"][mask], pairs["eta2"][mask], pairs["phi2"][mask], pdg_mass)
    return kin_from_muons(mu1), kin_from_muons(mu2)

rng = np.random.default_rng(20261105)
sim_mass = {}
rows = []
for ci, cj in top_cells:
    mask = in_jpsi & (ieta == ci) & (ipt == cj)
    kin1, kin2 = truth_pair(mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # out-of-domain muons are counted, not raised
        sim1 = model.sample(kin1["pt"], kin1["eta"], kin1["phi"], np.sign(pairs["q1"][mask]), rng=rng)
        sim2 = model.sample(kin2["pt"], kin2["eta"], kin2["phi"], np.sign(pairs["q2"][mask]), rng=rng)
    keep = sim1["in_domain"] & sim2["in_domain"]
    sim_mass[(ci, cj)] = pair_observables(
        sim1["reco_pt"][keep], sim1["reco_eta"][keep], sim1["reco_phi"][keep],
        sim2["reco_pt"][keep], sim2["reco_eta"][keep], sim2["reco_phi"][keep])["m"]
    rows.append({"ieta": ci, "ipt": cj, "n_pairs": int(mask.sum()),
                 "n_in_domain": int(keep.sum()), "in_domain_frac": float(keep.mean())})
sim_summary = pd.DataFrame(rows).set_index(["ieta", "ipt"])
print("sampled pairs per cell:")
display(sim_summary.round(3))
""")

md(r"""
## 5. Compare widths

Two width numbers are shown here:

* the **anchor** width is the Gaussian-core fit of the measured lineshape (section 2, and the definition used in ~BT~data/anchors_jpsi_v1.csv~BT~);
* the **model** width is ~BT~soft_core_sigma~BT~, the second moment of the mass distribution inside +/-3% of the resonance mass. This is the statistic the response model is trained against; it reproduces the fit core width without a fit, which keeps a two-component (core + tail) model tractable.

A plain Gaussian fit of the simulated distribution is also shown: it is biased low for the two-component mixture, so it is **not** the right comparison.
""")

code(r"""
rows = []
for ci, cj in top_cells:
    mass = sim_mass[(ci, cj)]
    soft = float(soft_core_sigma(torch.as_tensor(mass, dtype=torch.float64), float(pdg_mass))[0])
    counts, _ = np.histogram(mass, bins=edges)
    gauss = measure_anchor.fit_slice(counts, centers, region, pdg=pdg_mass)["fit"]
    sigma_data = float(anchors.loc[(ci, cj), "sigma_MeV"])
    rows.append({"ieta": ci, "ipt": cj,
                 "sigma_data_MeV": sigma_data,
                 "sigma_sim_soft_MeV": soft * 1e3,
                 "sigma_sim_gauss_MeV": gauss["sigma"] * 1e3 if gauss else np.nan,
                 "ratio_soft": soft * 1e3 / sigma_data,
                 "ratio_gauss": (gauss["sigma"] * 1e3 / sigma_data) if gauss else np.nan})
widths = pd.DataFrame(rows).set_index(["ieta", "ipt"])
display(widths.round(3))
print("median sim/data ratio, soft-core:", round(widths["ratio_soft"].median(), 3))
""")

code(r"""
fig, ax = plt.subplots(figsize=(5.6, 4))
ax.axhline(1.0, color="0.6", lw=1)
ax.scatter(widths["sigma_data_MeV"], widths["ratio_soft"],
           label="soft-core (training metric)", color="C0")
ax.scatter(widths["sigma_data_MeV"], widths["ratio_gauss"],
           label="naive Gaussian fit", color="C1", marker="s")
ax.set_xlabel("anchor sigma [MeV]")
ax.set_ylabel("simulated / measured width")
ax.set_ylim(0.7, 1.2)
ax.legend(frameon=False)
ax.set_title("response model vs fixture anchors")
plt.show()
""")

code(r"""
for ci, cj in top_cells[:2]:
    mask = in_jpsi & (ieta == ci) & (ipt == cj)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(m[mask], bins=edges, histtype="step", density=True, color="C0",
            label="fixture data")
    ax.hist(sim_mass[(ci, cj)], bins=edges, histtype="step", density=True, color="C1",
            label="response model")
    ax.set_xlabel("m(mu mu) [GeV]")
    ax.set_ylabel("normalised pairs / bin")
    ax.set_title(f"cell abs(eta) {eta_edges[ci]:.1f}-{eta_edges[ci+1]:.1f}, "
                 f"pT {pt_edges[cj]:.0f}-{pt_edges[cj+1]:.0f} GeV")
    ax.legend(frameon=False)
    plt.show()
""")

md(r"""
## Notes

* The fixture is a stratified subsample: its anchor fits are within a few percent of the full-dataset values in ~BT~data/anchors_jpsi_v1.csv~BT~, but they are not a physics measurement.
* The response model is calibrated per muon in the kinematic domain 3.5 <= pT <= 40 GeV, abs(eta) <= 2.4; muons leaving the domain are flagged with ~BT~in_domain = False~BT~ (and raise a ~BT~DomainWarning~BT~ unless silenced). The ~BT~in_domain_frac~BT~ column above shows how many pairs survive.
* The model is a *fast simulation* layer: it is not a replacement for a full Geant4 simulation.
* Next steps: ~BT~scripts/reproduce.py --fixture~BT~ runs the full pipeline smoke test, ~BT~docs/interface.md~BT~ documents the API, and ~BT~docs/perf.md~BT~ reports measured throughput and training cost on the release machine.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
}
NB.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(NB))
print("wrote", NB, "with", len(cells), "cells")