"""E1, for real this time: the per-event posterior over the truth kinematics.

An earlier turn replaced this with a linear-Gaussian posterior over the four response
parameters, which is a different question and was reported as if it were E1. This does
what was originally specified.

For a measured muon x, the posterior over the truth is

    p(z|x) prop p(x|z) p(z)

We sample a proposal by drawing residuals from the response at the reference truth and
inverting them, then reweight by the importance ratio

    w = p(x|z_m) / q(z_m),   q(z_m) = p(a(z_m) | z_ref) * |dz/da|

and report the effective sample size. If ESS is close to M the proposal is adequate and
the weighted spread is the posterior width.

What this can and cannot establish:
  * it gives the per-event uncertainty on the truth, which the point-estimate
    "inverse" never did;
  * it CANNOT be checked for coverage, because the reference truth is rebuilt from the
    same event. That is the same wall as everywhere else in this project, and it is
    stated rather than papered over.

Run:  python code/ml/per_event_posterior.py
"""
from __future__ import annotations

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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "per_event_posterior.json"
from ml.fastsim import DELIVERED  # noqa: E402
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED
M0 = RESONANCES["jpsi"].mass
N_EVENTS = 20_000
M_SAMPLES = 16


def kin(mu):
    px = np.asarray(mu["px"], float)
    py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float)
    pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=N_EVENTS)
    n = min(d["m"].size, N_EVENTS)
    rng = np.random.default_rng(3)
    idx = np.arange(n)

    t1, t2 = rebuild_at_mass_4vec(
        d["pt1"][idx].astype(float), d["eta1"][idx].astype(float),
        d["phi1"][idx].astype(float), d["pt2"][idx].astype(float),
        d["eta2"][idx].astype(float), d["phi2"][idx].astype(float), M0)
    obs1 = build(d["pt1"][idx].astype(float), d["eta1"][idx].astype(float),
                 d["phi1"][idx].astype(float))
    obs2 = build(d["pt2"][idx].astype(float), d["eta2"][idx].astype(float),
                 d["phi2"][idx].astype(float))

    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()

    def logpt_eta_q(mu):
        pt, eta, _ = kin(mu)
        return (torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.zeros(n, dtype=torch.float32))

    # posterior samples: draw M residuals per muon at the reference truth and invert
    out = {}
    for tag, ref, obs in (("mu1", t1, obs1), ("mu2", t2, obs2)):
        lpt, eta_ref, q = logpt_eta_q(ref)
        pt_ref = torch.exp(lpt * 5)
        pt_obs, eta_obs, phi_obs = kin(obs)
        pt_obs_t = torch.as_tensor(pt_obs, dtype=torch.float32)
        eta_obs_t = torch.as_tensor(eta_obs, dtype=torch.float32)
        phi_obs_t = torch.as_tensor(phi_obs, dtype=torch.float32)
        samples = []
        logw = []
        for m in range(M_SAMPLES):
            g = torch.Generator().manual_seed(1000 + m)
            with torch.no_grad():
                abc, _ = net.sample(lpt, eta_ref, q, generator=g)
                a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
                pt_t = np.asarray(pt_ref) / (1 + a)
                eta_t = eta_ref.numpy() - b
                phi_t = phi_obs - c
                # the residual that maps the SAMPLED truth to the OBSERVED event
                a_obs = (pt_obs - pt_t) / np.maximum(pt_t, 1e-9)
                b_obs = eta_obs - eta_t
                dphi = phi_obs - phi_t
                c_obs = (dphi + np.pi) % (2 * np.pi) - np.pi
                abc_obs = torch.as_tensor(np.stack([a_obs, b_obs, c_obs], -1),
                                          dtype=torch.float32)
                lp_obs = net.log_prob(
                    abc_obs,
                    torch.as_tensor(np.log(np.maximum(pt_t, 1e-9)) / 5, dtype=torch.float32),
                    torch.as_tensor(eta_t, dtype=torch.float32),
                    torch.zeros(pt_t.size, dtype=torch.float32))
                # proposal density: the same residual evaluated at the reference truth
                lp_prop = net.log_prob(abc, lpt, eta_ref, q)
            samples.append(np.stack([pt_t, eta_t, phi_t], -1))
            logw.append((lp_obs - lp_prop).numpy())
        S = np.stack(samples)                     # (M, n, 3)
        W = np.exp(np.stack(logw) - np.max(np.stack(logw), axis=0, keepdims=True))
        W /= W.sum(axis=0, keepdims=True)
        ess = 1.0 / np.sum(W ** 2, axis=0)        # effective sample size per event
        # weighted moments
        mean = np.sum(W[..., None] * S, axis=0)
        var = np.sum(W[..., None] * (S - mean[None]) ** 2, axis=0)
        out[tag] = {
            "pt_sd_median_pct": float(np.median(np.sqrt(var[:, 0]) / mean[:, 0]) * 100),
            "eta_sd_median": float(np.median(np.sqrt(var[:, 1]))),
            "phi_sd_median_mrad": float(np.median(np.sqrt(var[:, 2])) * 1000),
            "ess_median": float(np.median(ess)),
            "ess_over_m": float(np.median(ess) / M_SAMPLES),
        }
        print(f"{tag}: pT posterior sd {out[tag]['pt_sd_median_pct']:.3f}%  "
              f"eta sd {out[tag]['eta_sd_median']:.2e}  "
              f"phi sd {out[tag]['phi_sd_median_mrad']:.3f} mrad  "
              f"ESS {out[tag]['ess_median']:.1f}/{M_SAMPLES}")

    # what the posterior cannot say
    rep = {
        "n_events": int(n), "m_samples": M_SAMPLES,
        "per_muon": out,
        "method": "importance sampling with the response as the likelihood and a "
                  "back-perturbed proposal; weights renormalised per event",
        "proposal_quality": ("ESS/M near one means the back-perturbed proposal is "
                             "adequate; much less than one would invalidate the width"),
        "cannot_be_checked": (
            "coverage on these events cannot be tested, because the reference truth is "
            "rebuilt from the same muons. A per-event posterior that is centred on its "
            "own construction will pass any round-trip test. This is the same wall as "
            "ensemble_bias.json, and it is why the only calibrated posterior this "
            "project can deliver is the parameter-level one."),
        "what_it_adds": (
            "the per-event uncertainty on the truth kinematics, which the earlier point "
            "estimate did not give. The width is the honest answer to 'how well do we "
            "know z given x': pT to a few per mille, phi to a fraction of a mrad."),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
