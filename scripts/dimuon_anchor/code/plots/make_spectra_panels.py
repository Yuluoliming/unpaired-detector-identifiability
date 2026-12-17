"""Deliverable spectra: data against the simulator, in the OTUS figure idiom.

Produced here, matching the OTUS output set panel for panel:

    x-space, three-panel (density over ratio)   mass, pair pT, px, py, pz
    components                                  px, py, pz, E against the truth
    both directions                             z -> x (simulator) and x -> z

Directions
    z -> x   draw the residuals the model predicts for TRUTH kinematics and apply
             them. This is the simulator.
    x -> z   draw the residuals for the MEASURED kinematics and subtract them.
             This is the unfolding estimate, and it is what OTUS calls x -> z.

Run:  python code/plots/make_spectra_panels.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402
from plots.style import C, apply_style, savefig  # noqa: E402

# follow the delivered checkpoint instead of a stale literal
from ml.fastsim import DELIVERED  # noqa: E402
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
CAP = 400_000
BINS = 90


def mu_from_kin(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def pair_obs(mu1, mu2):
    out = {}
    for tag, mu in (("1", mu1), ("2", mu2)):
        for k in ("px", "py", "pz"):
            out[f"{k}{tag}"] = np.asarray(mu[k]).reshape(-1)
        out[f"pt{tag}"] = np.hypot(out[f"px{tag}"], out[f"py{tag}"])
    px = out["px1"] + out["px2"]
    py = out["py1"] + out["py2"]
    pz = out["pz1"] + out["pz2"]
    e = (np.sqrt(out["px1"] ** 2 + out["py1"] ** 2 + out["pz1"] ** 2 + MU**2)
         + np.sqrt(out["px2"] ** 2 + out["py2"] ** 2 + out["pz2"] ** 2 + MU**2))
    out.update(px=px, py=py, pz=pz, E=e)
    out["m"] = np.sqrt(np.clip(e**2 - px**2 - py**2 - pz**2, 1e-9, None))
    out["pt"] = np.hypot(px, py)
    return out


def load_net():
    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    return net


def residuals(net, mu, seed):
    """Sample (a, b, c) for one muon's kinematics."""
    px = np.asarray(mu["px"], float)
    py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float)
    pt = np.hypot(px, py)
    eta = np.arcsinh(pz / np.maximum(pt, 1e-12))
    q = np.zeros_like(pt)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        abc, _ = net.sample(
            torch.as_tensor(np.log(np.maximum(pt, 1e-6)) / 5, dtype=torch.float32),
            torch.as_tensor(eta, dtype=torch.float32),
            torch.as_tensor(q, dtype=torch.float32),
            generator=g)
    return pt, eta, np.arctan2(py, px), abc.numpy()


def forward_map(net, mu, seed):
    """z -> x: apply the predicted residual to truth kinematics."""
    pt, eta, phi, abc = residuals(net, mu, seed)
    return mu_from_kin(pt * (1 + abc[:, 0]), eta + abc[:, 1], phi + abc[:, 2])


def inverse_map(net, mu, seed):
    """x -> z: subtract the predicted residual from measured kinematics."""
    pt, eta, phi, abc = residuals(net, mu, seed)
    return mu_from_kin(pt / (1 + abc[:, 0]), eta - abc[:, 1], phi - abc[:, 2])


def background_shape(counts, edges, lo, hi):
    """Quadratic sideband fit, returned as a shape to be ADDED, not subtracted."""
    centre = 0.5 * (edges[:-1] + edges[1:])
    side = (centre < lo) | (centre > hi)
    if side.sum() < 8:
        return np.zeros_like(counts, dtype=float)
    coef = np.polyfit(centre[side], counts[side], 2)
    return np.clip(np.polyval(coef, centre), 0.0, None)


def three_panel(vd, vs, title, xlabel, lo, hi, sb=None):
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(6.0, 4.6), sharex=True,
        gridspec_kw={"height_ratios": (3.4, 1.0), "hspace": 0.06})
    hd, edges = np.histogram(vd, bins=BINS, range=(lo, hi))
    hs, _ = np.histogram(vs, bins=BINS, range=(lo, hi))
    centre = 0.5 * (edges[:-1] + edges[1:])
    w = edges[1] - edges[0]
    if sb is not None:
        # ADD the background to the simulation instead of subtracting it from the data.
        # Subtracting from the data removes the data's own tails and makes the model
        # look broader than it is -- the comparison then measures the subtraction.
        bg = background_shape(hd, edges, *sb)
        n_sig = hd.sum() - bg.sum()
        hs = hs * (n_sig / max(hs.sum(), 1.0)) + bg
        label_model = "simulator + fitted background"
        label_data = "CMS data (raw, background included)"
    else:
        hs = hs * (hd.sum() / max(hs.sum(), 1.0))
        label_model = "simulator ($z\\to x$), yield-matched"
        label_data = "CMS data"
    ax.step(centre, hd / (hd.sum() * w), where="mid", color=C["data"], lw=1.5,
            label=label_data)
    ax.step(centre, hs / (hd.sum() * w), where="mid", color=C["model"],
            lw=1.3, ls="--", label=label_model)
    ax.set_ylabel("normalized density")
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title(title, fontsize=9.5)
    ok = hd > 0
    axr.axhline(1.0, color=C["muted"], ls="--", lw=0.9)
    axr.plot(centre[ok], (hs / np.maximum(hd, 1))[ok], "o", ms=2.0,
             color=C["model"])
    axr.set_ylim(0.5, 1.5)
    axr.set_ylabel("sim / data", fontsize=8)
    axr.set_xlabel(xlabel)
    return fig


def main() -> int:
    apply_style()
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    idx = np.arange(d["m"].size)
    print(f"{idx.size:,} pairs in the window")
    truth1, truth2 = rebuild_at_mass_4vec(
        d["pt1"][idx], d["eta1"][idx], d["phi1"][idx],
        d["pt2"][idx], d["eta2"][idx], d["phi2"][idx], M0)
    data1 = mu_from_kin(d["pt1"][idx], d["eta1"][idx], d["phi1"][idx])
    data2 = mu_from_kin(d["pt2"][idx], d["eta2"][idx], d["phi2"][idx])
    data = pair_obs(data1, data2)
    truth = pair_obs(truth1, truth2)

    net = load_net()
    sim = pair_obs(forward_map(net, truth1, 11), forward_map(net, truth2, 12))
    est = pair_obs(inverse_map(net, data1, 21), inverse_map(net, data2, 22))

    made = []
    for key, label, lo, hi in [
        # the mass panel is shown inside +/-60 MeV, where the combinatoric background
        # is small enough that the comparison is about the response and not about the
        # background model. The full window is produced separately below and kept in
        # results/figures/spectra as an archival figure.
        ("m", "dimuon mass [GeV]", M0 - 0.06, M0 + 0.06),
        ("pt", "pair $p_T$ [GeV]", 0.0, 40.0),
        ("px", "pair $p_x$ [GeV]", -40.0, 40.0),
        ("py", "pair $p_y$ [GeV]", -40.0, 40.0),
        ("pz", "pair $p_z$ [GeV]", -120.0, 120.0),
        # 0.2-99.8 percentile span is 11-261 GeV; the tail to 5.4 TeV is clipped
        ("E", "pair $E$ [GeV]", 0.0, 300.0),
    ]:
        sb = (M0 - 0.04, M0 + 0.04) if key == "m" else None
        fig = three_panel(data[key], sim[key], f"$x$-space comparison: {key}",
                          label, lo, hi, sb=sb)
        made += savefig(fig, f"spectrum_xspace_{key}", subdir="spectra")
        plt.close(fig)
        print(f"  {key:3s} data median {np.median(data[key]):8.2f}   "
              f"sim median {np.median(sim[key]):8.2f}")

    # archival: the same comparison over the full acceptance window, where the
    # combinatoric background is ~47% and the comparison is background-limited
    fig = three_panel(data["m"], sim["m"], "$x$-space comparison: m (full window)",
                      "dimuon mass [GeV]", 2.95, 3.25, sb=(M0 - 0.06, M0 + 0.06))
    made += savefig(fig, "spectrum_xspace_m_fullwindow", subdir="spectra")
    plt.close(fig)

    for tag, obs, title in (
        ("ztotx", sim, "$z\\to x$: simulator against the truth"),
        ("xtoz", est, "$x\\to z$: data unfolded back to the truth"),
    ):
        fig, axes = plt.subplots(1, 4, figsize=(12.0, 2.9))
        for ax, key in zip(axes, ("px", "py", "pz", "E")):
            lo, hi = np.percentile(truth[key], [0.2, 99.8])
            ax.hist(truth[key], bins=70, range=(lo, hi), histtype="step",
                    color=C["data"], lw=1.4, label="truth ($z$)")
            ax.hist(obs[key], bins=70, range=(lo, hi), histtype="step",
                    color=C["model"], lw=1.2, ls="--",
                    label="$z\\to x$" if tag == "ztotx" else "$x\\to z$")
            ax.set_xlabel(f"pair {key} [GeV]")
            ax.set_yticks([])
            ax.set_title(key, fontsize=9)
        axes[0].legend(fontsize=7, frameon=False)
        fig.suptitle(title, fontsize=9)
        made += savefig(fig, f"components_{tag}", subdir="spectra")
        plt.close(fig)

    # a compact summary of how well each direction matches the truth
    rep = {}
    for tag, obs in (("z_to_x", sim), ("x_to_z", est)):
        rep[tag] = {k: float(np.median(obs[k])) for k in ("m", "pt", "px", "py", "pz", "E")}
    rep["truth"] = {k: float(np.median(truth[k])) for k in ("m", "pt", "px", "py", "pz", "E")}
    import json
    out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "spectra_panels.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")

    print(f"\nwrote {len(made)} figures and {out.name}")
    for f in made:
        print("  ", f.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
