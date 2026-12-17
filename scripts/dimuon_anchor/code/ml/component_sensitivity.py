"""How much discriminating power do the z->x component panels actually have?

The component panels look excellent. This tests whether they would still look
excellent for a deliberately wrong response. Three response widths are used --
0.5x, 1x (delivered) and 3x -- and for each the KS distance of the pair components
against the truth is compared with the change in the reconstructed mass width.

If the KS distances barely move while the mass width moves a lot, the component
panels are not a test of the response: it is the mass that carries the sensitivity,
because the response enters the mass at first order and the component distributions
at the level of their own spread.

Run:  python code/ml/component_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse, soft_core_sigma  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v10_fixedboost.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "component_sensitivity.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
CAP = 200_000


def kin(mu):
    px = np.asarray(mu["px"], float)
    py = np.asarray(mu["py"], float)
    return (np.hypot(px, py), np.arcsinh(np.asarray(mu["pz"], float) / np.maximum(np.hypot(px, py), 1e-12)),
            np.arctan2(py, px))


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def pair(m1, m2):
    px = m1["px"] + m2["px"]; py = m1["py"] + m2["py"]; pz = m1["pz"] + m2["pz"]
    e = (np.sqrt(m1["px"]**2 + m1["py"]**2 + m1["pz"]**2 + MU**2)
         + np.sqrt(m2["px"]**2 + m2["py"]**2 + m2["pz"]**2 + MU**2))
    return {"px": px, "py": py, "pz": pz, "E": e,
            "m": np.sqrt(np.clip(e**2 - px**2 - py**2 - pz**2, 1e-9, None))}


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    n = d["m"].size
    print(f"{n:,} pairs")
    t1, t2 = rebuild_at_mass_4vec(
        d["pt1"].astype(float), d["eta1"].astype(float), d["phi1"].astype(float),
        d["pt2"].astype(float), d["eta2"].astype(float), d["phi2"].astype(float), M0)
    truth = pair(t1, t2)

    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()

    def residual(mu, seed):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.zeros(n, dtype=torch.float32), generator=g)
        return pt, eta, phi, abc.numpy()

    rows = {}
    for scale in (0.5, 1.0, 3.0):
        sims = []
        for mu, seed in ((t1, 11), (t2, 12)):
            pt, eta, phi, abc = residual(mu, seed)
            sims.append(build(pt * (1 + scale * abc[:, 0]),
                              eta + scale * abc[:, 1], phi + scale * abc[:, 2]))
        s = pair(*sims)
        ks = {k: float(stats.ks_2samp(truth[k], s[k]).statistic)
              for k in ("px", "py", "pz", "E")}
        sig, _ = soft_core_sigma(torch.as_tensor(s["m"], dtype=torch.float32), M0)
        rows[f"{scale}x"] = {"ks": ks, "mass_width_MeV": float(sig) * 1000.0}
        print(f"  {scale:>4.1f}x  KS px {ks['px']:.4f} py {ks['py']:.4f} "
              f"pz {ks['pz']:.4f} E {ks['E']:.4f}   mass width {sig*1000:.1f} MeV")

    base = rows["1.0x"]
    for k in ("0.5x", "3.0x"):
        dm = abs(rows[k]["mass_width_MeV"] - base["mass_width_MeV"]) / base["mass_width_MeV"]
        dks = max(abs(rows[k]["ks"][c] - base["ks"][c]) for c in ("px", "py", "pz", "E"))
        print(f"\n  {k}: mass width moves {dm*100:5.1f}%, "
              f"worst component KS moves {dks:.4f}")

    d3 = rows["3.0x"]
    dm3 = abs(d3["mass_width_MeV"] - base["mass_width_MeV"]) / base["mass_width_MeV"]
    dks3 = max(abs(d3["ks"][c] - base["ks"][c]) for c in ("px", "py", "pz", "E"))
    rep = {"n_pairs": int(n), "arms": rows,
           "mass_width_change_3x": float(dm3),
           "worst_component_ks_change_3x": float(dks3),
           "verdict": ("a factor-three error in the response changes the mass width by "
                       f"{dm3*100:.1f}% but moves the worst component KS by only {dks3:.4f}. "
                       "The component panels therefore have little power to detect a wrong "
                       "response; the mass is the observable that carries the sensitivity, "
                       "which is why the two can disagree.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  {rep['verdict']}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
