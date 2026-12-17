"""Validate the pair-level encoder (code/ml/encoder_pair.py).

Three tests, in increasing order of "does this mean anything".

T1  SIMULATION CLOSURE (decisive, needs no background model)
    truth z --D--> reco x --E--> z_hat .  Does |z_hat - z| beat |x - z|?
    If the encoder does not reduce the per-muon pT residual, it is not an encoder.

T2  MASS PROJECTION IS EXACT (a sanity gate, must be trivially true)
    The encoded pair mass must equal m0 to machine precision, because step 2 of
    the encoder is an exact projection. If this fails, the four-vector math is
    wrong (this exact check would have caught the earlier shape bugs instantly).

T3  CORRECTION SIZE vs THE INDEPENDENT ANCHOR (data side, non-circular)
    On real data, the spread of the applied mass scale must be compatible with
    the anchor's sigma_m/mu. The anchor was measured by a Voigt/Gauss fit with a
    completely different method, so agreement is informative. NOTE: in the
    J/psi window this stream is background dominated (median pair pT 26 GeV vs a
    2.4 GeV prior), so the observed spread is an UPPER BOUND; the Upsilon window
    is closer to signal dominated.

Run:  python code/ml/validate_encoder.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from ml.encoder import BayesEncoder  # noqa: E402
from ml.encoder_pair import dimuon_mass, encode_pairs, summary  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402

DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_kin(m_lo, m_hi, cap):
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {k: np.concatenate(v)[:cap] for k, v in acc.items()}


def residual_stats(pt_est, pt_true):
    r = (pt_est - pt_true) / pt_true
    return (float(np.sqrt(np.mean(r * r))), float(np.mean(r)))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(CKPT, device="cpu", seed=2024)
    result = {"checkpoint": CKPT.name, "training_set": ["jpsi", "z"],
              "held_out": ["psi2s", "ups1s"]}

    # ---------------- T1: simulation closure ----------------------------
    print("=" * 74)
    print("T1  simulation closure:  truth --D--> reco --E--> z_hat")
    region = "jpsi"
    m0 = RESONANCES[region].mass
    edges = np.load(HISTS)[f"m_edges_{region}"]
    kin = load_kin(float(edges[0]), float(edges[-1]), cap=300_000)
    rng = np.random.default_rng(7)
    n = min(120_000, kin["pt1"].size)
    take = rng.choice(kin["pt1"].size, n, replace=False)
    # truth proxy: observed pair kinematics rebuilt at the PDG mass
    obs = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                           kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
    eta1_cm = 0.5 * (kin["eta1"][take] - kin["eta2"][take])
    phi1_cm = wrap(kin["phi1"][take] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                    eta1_cm, phi1_cm)
    t1, t2 = kin_from_muons(mu1), kin_from_muons(mu2)
    r = sim.dimuon(t1["pt"], t1["eta"], t1["phi"], kin["q1"][take],
                   t2["pt"], t2["eta"], t2["phi"], kin["q2"][take])
    reco = {"pt1": r["pt1"], "eta1": r["eta1"], "phi1": r["phi1"],
            "q1": kin["q1"][take],
            "pt2": r["pt2"], "eta2": r["eta2"], "phi2": r["phi2"],
            "q2": kin["q2"][take]}
    truth = {"pt1": t1["pt"], "eta1": t1["eta"], "pt2": t2["pt"], "eta2": t2["eta"]}

    enc = BayesEncoder(str(CKPT), region=region)
    print(f"  truth prior: {enc.n_prior:,} Pythia muons; events: {n:,}")
    rec_1 = residual_stats(reco["pt1"], truth["pt1"])
    rec_2 = residual_stats(reco["pt2"], truth["pt2"])
    rms_before = 0.5 * (rec_1[0] + rec_2[0])
    bias_before = 0.5 * (rec_1[1] + rec_2[1])
    print(f"  reco only            rms {rms_before*100:6.3f}%  "
          f"bias {bias_before*100:+6.3f}%")
    t1 = {"n_events": int(n), "prior_muons": enc.n_prior,
          "rms_before": rms_before, "bias_before": bias_before}
    # CONTROL: mass projection alone (no Bayes step) vs projection + Bayes.
    # This is the experiment that separates the two contributions, which the
    # earlier single-run version could not do.
    for tag, use_bayes in (("projection_only", False), ("projection_bayes", True)):
        o = encode_pairs(enc, reco, m0, bayes=use_bayes)
        e1 = residual_stats(o["pt1"], truth["pt1"])
        e2 = residual_stats(o["pt2"], truth["pt2"])
        rms_after = 0.5 * (e1[0] + e2[0])
        m_chk = dimuon_mass(o["pt1"], o["eta1"], o["phi1"],
                            o["pt2"], o["eta2"], o["phi2"])
        print(f"  {tag:18s} rms {rms_after*100:6.3f}%  "
              f"bias {0.5*(e1[1]+e2[1])*100:+6.3f}%  "
              f"ratio {rms_after/rms_before:5.3f}  "
              f"max|m/m0-1| {np.max(np.abs(m_chk/m0-1)):.2e}")
        t1[tag] = {"rms_after": rms_after,
                   "ratio": rms_after / rms_before,
                   "bias_after": 0.5 * (e1[1] + e2[1]),
                   "max_mass_deviation": float(np.max(np.abs(m_chk / m0 - 1.0))),
                   "verdict": "PASS" if rms_after < rms_before else "FAIL"}
        if use_bayes:
            m_after = m_chk
            out = o
    result["T1_closure"] = t1
    print("  (theory for a common-scale mass constraint: rms -> rms/sqrt(2) = "
          f"{rms_before/np.sqrt(2)*100:.3f}%)")

    # ---------------- T2: exact mass projection ------------------------
    print("=" * 74)
    print("T2  mass projection must be exact (machine precision)")
    dev = float(np.max(np.abs(m_after / m0 - 1.0)))
    print(f"  max |m_encoded/m0 - 1| over {n:,} events = {dev:.3e}")
    result["T2_mass_projection"] = {
        "max_rel_deviation": dev,
        "verdict": "PASS" if dev < 1e-9 else "FAIL",
    }

    # ---------------- T3: correction size vs the anchor ------------------
    print("=" * 74)
    print("T3  applied correction vs the independent anchor measurement")
    anc = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json")
                     .read_text(encoding="utf-8"))
    t3 = {}
    for region in ("jpsi", "ups1s"):
        m0r = RESONANCES[region].mass
        e = np.load(HISTS)[f"m_edges_{region}"]
        k = load_kin(float(e[0]), float(e[-1]), cap=200_000)
        e_enc = BayesEncoder(str(CKPT), region=region)
        o = encode_pairs(e_enc, k, m0r)
        s = summary(o, m0r)
        fit = anc["regions"][region]["inclusive"].get("fit")
        anchor_rel = (fit["sigma"] / fit["mu"]) if fit else float("nan")
        s["anchor_sigma_over_mu"] = float(anchor_rel)
        s["measured_over_anchor"] = s["mass_scale_sigma_robust"] / anchor_rel
        t3[region] = s
        print(f"  {region:6s} n={s['n_pairs']:>7,}  "
              f"scale spread {s['mass_scale_sigma_robust']*100:6.3f}%  "
              f"anchor sigma/mu {anchor_rel*100:6.3f}%  "
              f"ratio {s['measured_over_anchor']:5.2f}")
        print(f"         beta (Bayes-only) shift median "
              f"{s['bayes_shift_median']*100:+.4f}%, "
              f"posterior sd median {s['posterior_sd_median']*100:.3f}%")
    print("  NOTE: the J/psi window is background dominated in this trigger")
    print("        stream, so its spread is an UPPER BOUND on the true scale")
    print("        spread; Upsilon is closer to signal dominated.")
    result["T3_correction_vs_anchor"] = t3

    (OUT / "encoder_validation.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")
    print("=" * 74)
    print(f"wrote {OUT/'encoder_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
