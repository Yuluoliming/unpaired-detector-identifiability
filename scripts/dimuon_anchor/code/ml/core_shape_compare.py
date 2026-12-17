"""Core-shape comparison in the signal window, done in count space.

Two bugs sank the first two attempts: the background was fitted on sidebands that still
contained signal, and the histograms were built with density=True but normalised as if
they summed to one (a density histogram sums to 1/binwidth). Both are fixed here.

The quantity: inside +-60 MeV of the J/psi, where the combinatoric background is a few
percent, what are the mode, the FWHM and the peak height of the simulator against the
data? This is where the peak shape is actually visible; over the full acceptance window
the background's own uncertainty is larger than the effect.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "core_shape_compare.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
ARMS = {
    "v17 delivered": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "v19 K=1": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v19_k1.pt",
    "v20 position fixed": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v20_pos.pt",
    "v21 position + skew": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v21_skew.pt",
    "v22 tight angular cap": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v22_tight.pt",
    "v23 all fixes, 0.003 cap": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v23_all.pt",
    "v24 cap 0.01, ftail 0.02": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v24_ft002.pt",
    "v25 combined": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v25_combined.pt",
    "v26 tight cap + mean limits": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt",
}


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


def shape(h):
    """Mode (parabolic), FWHM and peak height of a probability-per-bin histogram."""
    k = int(np.argmax(h))
    mode = h_arg = None
    if 0 < k < h.size - 1:
        y0, y1, y2 = h[k - 1], h[k], h[k + 1]
        den = y0 - 2 * y1 + y2
        mode = k + (0.5 * (y0 - y2) / den if den != 0 else 0.0)
    else:
        mode = float(k)
    half = 0.5 * h.max()
    above = np.flatnonzero(h >= half)
    fwhm = float(above[-1] - above[0] + 1) if above.size else float("nan")
    return {"mode_bin": mode, "fwhm_bins": fwhm, "peak": float(h.max())}


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=200_000)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    k1, k2 = kin(t1), kin(t2)

    NB, HALF = 60, 0.06
    edges = np.linspace(M0 - HALF, M0 + HALF, NB + 1)
    centre = 0.5 * (edges[:-1] + edges[1:])
    hd, _ = np.histogram(data, bins=edges)
    # background from the OUTER part of the acceptance window, extrapolated inwards
    wide = np.linspace(M0 - 0.15, M0 + 0.15, 121)
    wc = 0.5 * (wide[:-1] + wide[1:])
    hw, _ = np.histogram(data, bins=wide)
    outer = np.abs(wc - M0) > 0.10
    bg = np.maximum(np.polyval(np.polyfit(wc[outer], hw[outer], 2), centre), 0.0)
    print(f"background inside the signal window: {bg.sum()/hd.sum()*100:.1f}% of the data")

    pd_data = hd / hd.sum()
    ref = shape(pd_data)
    print(f"\n{'arm':26s} {'mode-M0':>9s} {'FWHM':>7s} {'peak':>7s} "
          f"{'dmode':>8s} {'dFWHM':>8s}")
    print(f"{'data (raw)':26s} {(centre[int(ref['mode_bin'])]-M0)*1000:+9.2f} "
          f"{ref['fwhm_bins']*(edges[1]-edges[0])*1000:7.1f} {ref['peak']:7.4f} "
          f"{'-':>8s} {'-':>8s}")
    rows = {"data": {"mode_MeV": float((centre[int(ref["mode_bin"])] - M0) * 1000),
                     "fwhm_MeV": ref["fwhm_bins"] * (edges[1] - edges[0]) * 1000,
                     "peak": ref["peak"]}}
    step = edges[1] - edges[0]
    for name, rel in ARMS.items():
        p = ROOT / rel
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu")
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
        hs, _ = np.histogram(sim, bins=edges)
        n_sig = hd.sum() - bg.sum()
        pd_sim = (hs * (n_sig / max(hs.sum(), 1.0)) + bg) / hd.sum()
        st = shape(pd_sim)
        mode_mev = float((centre[0] + st["mode_bin"] * step - M0) * 1000)
        fwhm = st["fwhm_bins"] * step * 1000
        rows[name] = {"mode_MeV": mode_mev, "fwhm_MeV": fwhm, "peak": st["peak"],
                      "dmode_MeV": mode_mev - rows["data"]["mode_MeV"],
                      "dFWHM_pct": (fwhm / rows["data"]["fwhm_MeV"] - 1) * 100}
        print(f"{name:26s} {mode_mev:+9.2f} {fwhm:7.1f} {st['peak']:7.4f} "
              f"{rows[name]['dmode_MeV']:+8.2f} {rows[name]['dFWHM_pct']:+8.1f}")

    rep = {"window_MeV": HALF * 2000, "data": rows["data"],
           "arms": {k: v for k, v in rows.items() if k != "data"},
           "note": "count-space histograms, background from the outer window"}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
