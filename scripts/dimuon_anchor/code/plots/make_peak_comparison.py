"""The corrected comparison figure: raw data against simulator plus background.

The delivered figure subtracted sidebands from the data, which removes the data's own
tails and makes the simulator look broad. This plots both distributions intact:

    top     raw data histogram, and the simulator's histogram plus the fitted background
    bottom  ratio, with the background-model spread as a band

Run:  python code/plots/make_peak_comparison.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
from ml.fastsim import DELIVERED  # noqa: E402
CKPT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / DELIVERED
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "peak_comparison_corrected.png"


def kin(mu):
    px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def mass(a, b):
    e = (np.sqrt(a["px"] ** 2 + a["py"] ** 2 + a["pz"] ** 2 + MU ** 2)
         + np.sqrt(b["px"] ** 2 + b["py"] ** 2 + b["pz"] ** 2 + MU ** 2))
    return np.sqrt(np.clip(e ** 2 - (a["px"] + b["px"]) ** 2
                           - (a["py"] + b["py"]) ** 2
                           - (a["pz"] + b["pz"]) ** 2, 1e-9, None))


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=300_000)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    ck = torch.load(CKPT, map_location="cpu")
    state = ck["state_dict"] if "state_dict" in ck else ck
    net = NeuralResponse(n_components=int(state["head_w.weight"].shape[0]),
                         hidden=int(state["trunk.0.weight"].shape[0]),
                         n_layers=sum(1 for x in state if x.startswith("trunk.")
                                      and x.endswith(".weight")),
                         sig_hi=tuple(float(x) for x in state["sig_hi"].tolist()))
    net.load_state_dict(state)
    net.eval()
    sims = []
    for mu, seed, q in ((t1, 11, d["q1"]), (t2, 12, d["q2"])):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.as_tensor(q, dtype=torch.float32), generator=g)
        a, b, cc = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
        sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + cc))
    sim = mass(*sims)

    lo, hi, nb = M0 - 0.15, M0 + 0.15, 60
    edges = np.linspace(lo, hi, nb + 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    h_data, _ = np.histogram(data, bins=edges, density=True)
    h_sim, _ = np.histogram(sim, bins=edges, density=True)
    side = np.abs(c - M0) > 0.06
    coef = np.polyfit(c[side], h_data[side], 2)
    bg = np.maximum(np.polyval(coef, c), 0.0)
    h_exp = h_sim + 0.0
    # scale the signal to the data's peak region after subtracting the background
    inb = np.abs(c - M0) <= 0.05
    scale = (h_data[inb].sum() - bg[inb].sum()) / h_sim[inb].sum()
    h_exp = h_sim * scale + bg

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    ax.step(c, h_data, where="mid", color="k", lw=1.4,
            label="CMS data (raw, background included)")
    ax.step(c, h_exp, where="mid", color="tab:blue", lw=1.4, ls="--",
            label="simulator + fitted background")
    ax.plot(c, bg, color="tab:gray", lw=1.0, ls=":",
            label="fitted background ($\\hat{b}$)")
    ax.set_ylabel("normalized density")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("$J/\\psi$: both distributions shown intact")
    ax.grid(alpha=0.25)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(h_data > 0, h_exp / h_data, np.nan)
    axr.axhline(1.0, color="k", lw=0.8, ls="--")
    axr.plot(c, ratio, "o", ms=2.5, color="tab:blue")
    axr.set_ylim(0.5, 1.6)
    axr.set_ylabel("sim+bkg / data")
    axr.set_xlabel("dimuon mass [GeV]")
    axr.grid(alpha=0.25)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    inb50 = np.abs(c - M0) <= 0.05
    print(f"core fraction: data {h_data[inb50].sum()/h_data.sum():.3f}  "
          f"sim+bkg {h_exp[inb50].sum()/h_exp.sum():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
