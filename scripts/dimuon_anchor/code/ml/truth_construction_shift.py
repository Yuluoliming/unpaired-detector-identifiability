"""How much of the "response" is our own truth construction?

The truth is not measured: it is built by rescaling each observed pair so its invariant
mass equals the PDG value (rebuild_at_mass_4vec). That rescaling moves pT by some amount,
and the response the fit then learns is the residual between the data and that
construction -- not between the data and the true muon momentum.

If the construction's own pT shift is comparable to the response's fitted scale, then the
quantity called R(y|x) is partly an artefact of the definition, and no closure built on
it can separate the two. This measures the shift directly.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "truth_construction_shift.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=300_000)
    i = np.arange(d["m"].size)
    obs_pt1, obs_eta1 = d["pt1"][i], d["eta1"][i]
    obs_pt2, obs_eta2 = d["pt2"][i], d["eta2"][i]
    t1, t2 = rebuild_at_mass_4vec(obs_pt1, obs_eta1, d["phi1"][i],
                                  obs_pt2, obs_eta2, d["phi2"][i], M0)

    def kin(mu):
        px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
        pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
        return pt, np.arcsinh(pz / np.maximum(pt, 1e-12))

    tr_pt1, tr_eta1 = kin(t1)
    tr_pt2, tr_eta2 = kin(t2)
    # the observed mass, and the shift the construction applies to reach the PDG value
    m_obs = d["m"][i]
    scale = M0 / m_obs - 1.0

    print(f"{i.size:,} pairs, observed mass median {np.median(m_obs):.4f} GeV")
    print(f"  applied mass scale to reach PDG: median {np.median(scale):+.4%}")
    for tag, a, b in (("muon 1", tr_pt1, obs_pt1), ("muon 2", tr_pt2, obs_pt2)):
        rel = b / np.maximum(a, 1e-9) - 1
        print(f"  {tag}: pT(obs)/pT(rebuilt) - 1 = median {np.median(rel):+.4%}  "
              f"68% [{np.percentile(rel,16):+.4%}, {np.percentile(rel,84):+.4%}]")
    rel_eta = np.concatenate([tr_eta1 - obs_eta1, tr_eta2 - obs_eta2])
    print(f"  eta(rebuilt) - eta(obs): median {np.median(rel_eta):+.2e}  "
          f"68% [{np.percentile(rel_eta,16):+.2e}, {np.percentile(rel_eta,84):+.2e}]")

    med_pt = float(np.median(np.concatenate([obs_pt1 / np.maximum(tr_pt1, 1e-9) - 1,
                                             obs_pt2 / np.maximum(tr_pt2, 1e-9) - 1])))
    a0_assumed = 0.009
    rep = {
        "n_pairs": int(i.size),
        "applied_mass_scale_median": float(np.median(scale)),
        "pt_shift_median": med_pt,
        "eta_shift_median": float(np.median(rel_eta)),
        "fisher_a0_assumed": a0_assumed,
        "ratio_construction_to_a0": abs(med_pt) / a0_assumed,
        "reading": (
            "rebuild_at_mass_4vec rescales the pair to the PDG mass, and in doing so moves "
            "each muon's pT. The response is then fitted as the residual between the data "
            "and this construction. Whatever fraction of the fitted scale is matched by "
            "the construction is not detector physics."),
        "consequence": (
            "if the construction's own pT shift is a sizeable fraction of the fitted "
            "scale, the fitted a0 is not separable from the choice of truth definition, "
            "and the identifiability result applies to the joint object "
            "(response + definition) rather than to the response alone."),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  construction's pT shift / assumed a0 = "
          f"{abs(med_pt)/a0_assumed:.2f}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
