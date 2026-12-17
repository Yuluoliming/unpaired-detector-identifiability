"""Headline experiment: explicit adversarial ambiguities of the detector response.

QUESTION
--------
With no generator-level truth and no MC, the only handle on R(y|x) is the
observed distribution g(y) plus side information (resonance anchors).  This
script builds pairs of *different* synthetic detector configurations
(R1, f1) != (R2, f2) whose observable distributions are statistically
indistinguishable at a stated sample size, and measures both

  * the (in)distinguishability with the frozen metrics in otus_core.metrics,
  * the displacement of the response itself (W1 of residuals, sigma ratio,
    tail-fraction ratio).

Three mechanisms, each a *constructed gauge family* (not a tuned near-miss):

  A1  resolution width  <->  truth-spectrum width   (exact Gaussian-variance
      exchange: smear the truth pT spectrum by exp(t z), narrow the detector
      by sqrt(sigma^2 - t^2); convolution invariant).
  A2  core width  <->  tail fraction at matched total variance (finite-
      statistics ambiguity: same mass-peak second moment, different shape).
  A3  charge-correlated (anti-symmetric) momentum bias  <->  unknown per-charge
      truth spectra (the mass peak is blind to the anti-symmetric combination
      at first order: m' = m sqrt((1+s)(1-s)) == m sqrt(1-s^2), sign-free).

All experiments are SYNTHETIC.  Truth is a boosted J/psi line; response is the
project's DetectorConfig family.  Counts are number of dimuon pairs per
pseudo-experiment.

Run:
  & "C:\\Program Files\\PyManager\\python.exe" code\\identify\\ambiguity.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT))

from otus_core import (  # noqa: E402
    DetectorConfig, SyntheticDetector, RESONANCES, kin_from_muons,
    lorentz_boost_dimuon, dimuon_from_kinematics,
    chi2_ndf, ks_1d, tail_ratio, wasserstein_1d,
)

OUT = ROOT / "results" / "identify"
OUT.mkdir(parents=True, exist_ok=True)
JSONL = OUT / "ambiguity.jsonl"
PNG = OUT / "ambiguity.png"

N_PAIRS = int(os.environ.get("AMB_N_PAIRS", 1_000_000))   # pairs per pseudo-experiment
N_REP = int(os.environ.get("AMB_N_REP", 3))               # independent seeds
MASS_EDGES = np.arange(2.70, 3.50 + 1e-9, 0.025)   # J/psi analysis window
PT_EDGES = np.logspace(np.log10(3.5), np.log10(120.0), 25)

CODE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
T0 = time.time()


# --------------------------------------------------------------------------- #
# truth generation (synthetic; independent boost of a J/psi line)
# --------------------------------------------------------------------------- #
def make_truth(n: int, rng: np.random.Generator) -> dict:
    m = RESONANCES["jpsi"].mass
    pt_pair = 6.0 + rng.exponential(6.0, n)
    y = rng.normal(0.0, 1.2, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    eta1cm = rng.uniform(-2.0, 2.0, n)
    phi1cm = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pt_pair, y, phi, m,
                                    eta1_cm=eta1cm, phi1_cm=phi1cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    # interleaved [mu1_0, mu2_0, mu1_1, mu2_1, ...] so that reshape(n, 2) pairs
    # the two muons of ONE event (and matches event_ids = repeat(arange(n), 2))
    inter = lambda key: np.stack([k1[key], k2[key]], axis=1).ravel()
    return {
        "pt": inter("pt"),
        "eta": inter("eta"),
        "phi": inter("phi"),
        "q": np.tile(np.array([1.0, -1.0]), n),
        "event_ids": np.repeat(np.arange(n), 2),
    }


def observed(resp: dict, n: int) -> dict:
    """Apply the analysis selection on reconstructed quantities and build pairs."""
    pt = resp["pt_reco"].reshape(n, 2)
    eta = resp["eta_reco"].reshape(n, 2)
    phi = resp["phi_reco"].reshape(n, 2)
    ok = resp["pass"].reshape(n, 2).all(axis=1)
    sel = ok & (pt > 3.5).all(axis=1) & (np.abs(eta) < 2.4).all(axis=1)
    d = dimuon_from_kinematics(pt[sel, 0], eta[sel, 0], phi[sel, 0],
                               pt[sel, 1], eta[sel, 1], phi[sel, 1])
    ptm = pt[sel].ravel()
    qm = resp["q"].reshape(n, 2)[sel].ravel()
    return {"m": d["m"], "pt": ptm, "n_sel": int(sel.sum()),
            "pt_plus": ptm[qm > 0], "pt_minus": ptm[qm < 0]}


# --------------------------------------------------------------------------- #
# gauge families: return (cfg1, truth1, cfg2, truth2) for a given seed
# --------------------------------------------------------------------------- #
T1 = 0.007   # log-pT truth smearing used by family A1 (0.7%)

CFG_A1 = DetectorConfig().replaced(
    res_b=0.0, tail_frac=0.0, tail_scale=1.0,
    common_mode_sigma=0.0, q_bias=0.0, scale=0.0,
)
CFG_B1 = CFG_A1.replaced(
    res_a0=float(np.sqrt(CFG_A1.res_a0 ** 2 - T1 ** 2)),
    scale=-0.5 * T1 ** 2,
)


def family_a1(n: int, seed: int):
    rng = np.random.default_rng(seed)
    truth = make_truth(n, rng)
    # (f1, R1): truth as generated, detector CFG_A1
    # (f2, R2): truth smeared by exp(T1 * z) per muon in pT,
    #           detector narrowed to sqrt(sigma_A^2 - T1^2)
    z = rng.standard_normal(truth["pt"].size)
    truth2 = dict(truth)
    truth2["pt"] = truth["pt"] * np.exp(T1 * z)
    return CFG_A1, truth, CFG_B1, truth2


def _tail_variance_factor(cfg: DetectorConfig) -> float:
    return 1.0 + cfg.tail_frac * (cfg.tail_scale ** 2 - 1.0)


def family_a2(n: int, seed: int, tail_frac_b: float):
    rng = np.random.default_rng(seed)
    truth = make_truth(n, rng)
    a = DetectorConfig()
    vb = a.tail_frac * (a.tail_scale ** 2 - 1.0)
    kb = float(np.sqrt(1.0 + vb / tail_frac_b))
    a0b = a.res_a0 * np.sqrt(_tail_variance_factor(a) /
                            (1.0 + tail_frac_b * (kb ** 2 - 1.0)))
    b = a.replaced(tail_frac=tail_frac_b, tail_scale=kb, res_a0=a0b)
    return a, truth, b, truth


S3 = 4.0e-4  # nominal q_bias


def family_a1_open(n: int, seed: int):
    """G2 exact gauge isolated from acceptance: wide-open efficiency.

    The pure multiplicative response (scale/bias/tails/angular noise) is kept;
    only the non-invertible acceptance is removed so that the Gaussian variance
    exchange is tested in the model class where it holds exactly.
    """
    cfg1, t1, cfg2, t2 = family_a1(n, seed)
    open_kw = dict(eta_max=1.0e9, pt_min=-1.0e9)
    return cfg1.replaced(**open_kw), t1, cfg2.replaced(**open_kw), t2


def family_a3c(n: int, seed: int):
    """q_bias as symmetry-breaking handle: SAME truth, opposite q_bias.

    Prediction from the blind-deconvolution symmetry argument: since the truth
    is charge-symmetric in this construction, the charge-resolved pT spectra
    *do* see the sign of q_bias (p small), whereas the mass spectrum cannot.
    """
    rng = np.random.default_rng(seed)
    truth = make_truth(n, rng)
    a = DetectorConfig().replaced(q_bias=+S3)
    b = DetectorConfig().replaced(q_bias=-S3)
    return a, truth, b, truth


def family_a3(n: int, seed: int):
    rng = np.random.default_rng(seed)
    truth = make_truth(n, rng)
    a = DetectorConfig().replaced(q_bias=+S3)
    b = DetectorConfig().replaced(q_bias=-S3)
    # absorb the *single-muon* charge-dependent shift into unknown per-charge
    # truth spectra: + muons scaled by (1+2s), - muons by (1-2s)
    tilt = np.where(truth["q"] > 0, 1.0 + 2.0 * S3, 1.0 - 2.0 * S3)
    truth2 = dict(truth)
    truth2["pt"] = truth["pt"] * tilt
    return a, truth, b, truth2


# --------------------------------------------------------------------------- #
# comparison with the frozen metrics
# --------------------------------------------------------------------------- #
def compare(obs1: dict, obs2: dict, resp1: dict, resp2: dict) -> dict:
    mA, mB = obs1["m"], obs2["m"]
    ks, p_ks = stats.ks_2samp(mA, mB)   # same statistic that metrics.ks_1d returns
    assert abs(ks - ks_1d(mA, mB)) < 1e-12
    c2, info = chi2_ndf(mA, mB, edges=MASS_EDGES)
    p_chi2 = float(stats.chi2.sf(info.get("chi2", np.nan), info.get("ndf", 1)))
    ksp_pt, p_pt = stats.ks_2samp(obs1["pt"], obs2["pt"])
    ksp_pl, p_pl = stats.ks_2samp(obs1["pt_plus"], obs2["pt_plus"])
    ksp_mi, p_mi = stats.ks_2samp(obs1["pt_minus"], obs2["pt_minus"])
    rA, rB = resp1["resid_pt"], resp2["resid_pt"]
    sA, sB = float(np.std(rA)), float(np.std(rB))
    w1 = wasserstein_1d(rA, rB)
    tr = tail_ratio(rA, rB, frac=0.05)
    qA = float(np.quantile(np.abs(rA), 0.95))
    qB = float(np.quantile(np.abs(rB), 0.95))
    return {
        "ks_mass": float(ks), "p_ks_mass": float(p_ks),
        "chi2_ndf_mass": float(c2), "p_chi2_mass": p_chi2,
        "ks_pt": float(ksp_pt), "p_ks_pt": float(p_pt),
        "ks_pt_plus": float(ksp_pl), "p_ks_pt_plus": float(p_pl),
        "ks_pt_minus": float(ksp_mi), "p_ks_pt_minus": float(p_mi),
        "sigma_A": sA, "sigma_B": sB, "sigma_rel_diff": abs(sA - sB) / sA,
        "w1_resid": w1, "w1_resid_norm": w1 / sA,
        "tail_ratio_95": tr, "q95_abs_A": qA, "q95_abs_B": qB,
        "n_mass_A": int(mA.size), "n_mass_B": int(mB.size),
        "n_pt_A": int(obs1["pt"].size), "n_pt_B": int(obs2["pt"].size),
    }


def append(records: list[dict]) -> None:
    with JSONL.open("a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=False) + "\n")


def rec(exp_id, prior, metric, value, seed, notes, n_pairs=N_PAIRS):
    return {
        "exp_id": exp_id, "n_pairs": int(n_pairs), "prior": prior,
        "metric": metric, "value": float(value), "n_rep": N_REP,
        "seed": int(seed), "time_s": round(time.time() - T0, 2),
        "code_hash": CODE_HASH, "notes": notes,
    }


# --------------------------------------------------------------------------- #
def run_family(name: str, builder, n_rep: int = N_REP, **kw):
    rows, cfgs = [], None
    for seed in range(n_rep):
        cfg1, t1, cfg2, t2 = builder(N_PAIRS, 1000 + seed, **kw)
        r1 = SyntheticDetector(cfg1, seed=10 * seed + 1).respond(
            t1, event_ids=t1["event_ids"])
        r2 = SyntheticDetector(cfg2, seed=10 * seed + 2).respond(
            t2, event_ids=t2["event_ids"])
        o1, o2 = observed(r1, N_PAIRS), observed(r2, N_PAIRS)
        res = compare(o1, o2, r1, r2)
        res["seed"] = 1000 + seed
        rows.append(res)
        if cfgs is None:
            cfgs = (cfg1, cfg2)
    # ---- aggregate --------------------------------------------------------
    agg = {k: [r[k] for r in rows] for k in rows[0] if isinstance(rows[0][k], (int, float))}
    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in agg.items()}
    d1, d2 = cfgs[0].to_dict(), cfgs[1].to_dict()
    diff = {k: float(d2[k] - d1[k]) for k in d1 if d1[k] != d2[k]}
    summary["cfg_diff"] = diff
    summary["cfg1"] = d1
    summary["cfg2"] = d2
    print(f"\n=== {name} ===")
    for k in ("p_ks_mass", "p_chi2_mass", "ks_mass", "chi2_ndf_mass",
              "p_ks_pt", "sigma_rel_diff", "w1_resid_norm", "tail_ratio_95"):
        print(f"  {k:16s} = {summary[k][0]:.6g} +- {summary[k][1]:.2g}")
    print(f"  cfg diff          = {json.dumps(diff)}")
    print(f"  n_mass per exp    = {rows[0]['n_mass_A']}")
    # ---- records ----------------------------------------------------------
    out = []
    for r in rows:
        out.append(rec(name, "none", "p_ks_mass", r["p_ks_mass"], r["seed"],
                       f"{name} mass-spectrum two-sample KS p-value"))
        out.append(rec(name, "none", "p_chi2_mass", r["p_chi2_mass"], r["seed"],
                       f"{name} binned chi2 p-value (chi2_ndf={r['chi2_ndf_mass']:.3f}, "
                       f"n_mass={r['n_mass_A']})"))
        out.append(rec(name, "none", "w1_resid_norm", r["w1_resid_norm"], r["seed"],
                       f"{name} W1(resid1,resid2)/sigma  tail_ratio={r['tail_ratio_95']:.3f} "
                       f"sigma_rel_diff={r['sigma_rel_diff']:.4f}"))
        out.append(rec(name, "none", "sigma_rel_diff", r["sigma_rel_diff"], r["seed"],
                       f"{name} relative difference of residual sigma"))
    med = lambda k: float(np.median([r[k] for r in rows]))
    out.append(rec(name + ":summary", "none", "p_ks_mass_median", med("p_ks_mass"),
                   -1, json.dumps({"cfg_diff": diff, "p_ks_median": med("p_ks_mass"),
                                   "p_chi2_median": med("p_chi2_mass"),
                                   "sigma_rel_diff": med("sigma_rel_diff"),
                                   "w1_resid_norm": med("w1_resid_norm"),
                                   "tail_ratio_95": med("tail_ratio_95")})))
    append(out)
    return rows, summary


# --------------------------------------------------------------------------- #
def load_real_jpsi():
    """Real CMS J/psi mass histogram (read-only product of measure_anchor.py)."""
    p = ROOT / "work" / "hists" / "anchor_mass_hists.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        if "h_jpsi" not in z or "m_edges_jpsi" not in z:
            return None
        h = z["h_jpsi"].sum(axis=(1, 2)).astype(float)
        edges = z["m_edges_jpsi"]
    return h, edges


def make_figure(results, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _mean(v):
        return float(v[0]) if isinstance(v, tuple) else float(v)

    real = load_real_jpsi()
    fig, axes = plt.subplots(len(results), 2, figsize=(12.5, 3.8 * len(results)),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    if len(results) == 1:
        axes = axes[None, :]
    titles = {"A1": "A1  resolution width <-> truth-spectrum width (exact Gaussian gauge)",
              "A1o": "A1o same gauge, acceptance opened (isolates G2)",
              "A2": "A2  core width <-> tail fraction at matched total variance",
              "A2b": "A2b core width <-> tail fraction (smaller tail shift)",
              "A3": "A3  charge-symmetric bias <-> per-charge truth spectrum (mass-blind)",
              "A3c": "A3c q_bias sign with SAME truth: charge-resolved spectra break it"}
    colors = {"A": "#1f77b4", "B": "#d62728"}
    for i, name in enumerate(results):
        s = summaries[name]
        ax, axr = axes[i, 0], axes[i, 1]
        # mean over reps as spectra: rebuild from the recorded KS-samples is not
        # possible after the fact, so the caller stores samples (see below).
        spec = spectra[name]
        centers = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
        densA = spec["A"] / spec["A"].sum()
        densB = spec["B"] / spec["B"].sum()
        width = np.diff(MASS_EDGES)
        ax.step(centers, densA / width, where="mid", color=colors["A"],
                label="model A (R1,f1)")
        ax.step(centers, densB / width, where="mid", color=colors["B"],
                ls="--", label="model B (R2,f2)")
        if real is not None:
            h, e = real
            c = 0.5 * (e[:-1] + e[1:])
            m = (c >= MASS_EDGES[0]) & (c <= MASS_EDGES[-1])
            if m.sum() > 10:
                w = np.diff(e)[m]
                ax.step(c[m], h[m] / h[m].sum() / w, where="mid", color="k",
                        alpha=0.45, lw=1.2,
                        label="real CMS J/psi (normalised)")
        ax.set_xlabel("reconstructed dimuon mass [GeV]")
        ax.set_ylabel("normalised density")
        ax.set_title(f"{titles[name]}", fontsize=9.5)
        ax.legend(fontsize=7.5)
        # residual panel: (B-A)/A per bin
        num = densB - densA
        den = np.maximum(densA, 1e-12)
        rel = num / den
        err = np.sqrt(densA * (1 - densA) / spec["n"] + 1e-24) / den
        axr.axhline(0.0, color="k", lw=0.8)
        axr.errorbar(centers, rel, yerr=err, fmt="o", ms=2.6, color=colors["B"],
                     lw=0.9, capsize=0)
        axr.set_xlabel("reconstructed dimuon mass [GeV]")
        axr.set_ylabel("(B - A) / A per bin")
        axr.set_title(
            f"p_KS(med)={s['p_ks_mass_median']:.2f}  "
            f"p_chi2(med)={s['p_chi2_mass_median']:.2f}\n"
            f"sigma_rel_diff={_mean(s['sigma_rel_diff']):.3f}  "
            f"W1/sigma={_mean(s['w1_resid_norm']):.3f}  "
            f"tail_ratio={_mean(s['tail_ratio_95']):.2f}", fontsize=8)
        axr.set_ylim(-1.2, 1.2)
    fig.suptitle("Adversarial ambiguities of R(y|x) from g(y) alone (SYNTHETIC detector; "
                 f"{N_PAIRS:,} pairs/pseudo-experiment, {N_REP} seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG, dpi=140)
    plt.close(fig)
    print(f"\nwrote {PNG}")


spectra: dict[str, dict] = {}


def run_family_with_spectrum(name, builder, **kw):
    rows, summary = run_family(name, builder, **kw)
    # store rep-0 histograms for the figure
    cfg1, t1, cfg2, t2 = builder(N_PAIRS, 1000, **kw)
    r1 = SyntheticDetector(cfg1, seed=1).respond(t1, event_ids=t1["event_ids"])
    r2 = SyntheticDetector(cfg2, seed=2).respond(t2, event_ids=t2["event_ids"])
    o1, o2 = observed(r1, N_PAIRS), observed(r2, N_PAIRS)
    hA = np.histogram(o1["m"], bins=MASS_EDGES)[0].astype(float)
    hB = np.histogram(o2["m"], bins=MASS_EDGES)[0].astype(float)
    spectra[name] = {"A": hA, "B": hB, "n": int(o1["m"].size + o2["m"].size)}
    summary["p_ks_mass_median"] = float(np.median([r["p_ks_mass"] for r in rows]))
    summary["p_chi2_mass_median"] = float(np.median([r["p_chi2_mass"] for r in rows]))
    return rows, summary


def main() -> int:
    print(f"code_hash={CODE_HASH}  n_pairs={N_PAIRS:,}  n_rep={N_REP}")
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    families = [
        ("A1", family_a1, {}),
        ("A1o", family_a1_open, {}),
        ("A2", family_a2, {"tail_frac_b": 0.060}),
        ("A2b", family_a2, {"tail_frac_b": 0.052}),
        ("A3", family_a3, {}),
        ("A3c", family_a3c, {}),
    ]
    summaries = {}
    names = []
    for name, builder, kw in families:
        if only is not None and name not in only:
            continue
        rows, summ = run_family_with_spectrum(name, builder, **kw)
        summaries[name] = summ
        names.append(name)
    if only is None:
        make_figure(names, summaries)

    def clean(d):
        out = {}
        for k, v in d.items():
            if k in ("cfg1", "cfg2"):
                continue
            if isinstance(v, tuple) and len(v) == 2:
                out[k] = {"mean": float(v[0]), "std": float(v[1])}
            else:
                out[k] = v
        return out

    if only is None:
        (OUT / "ambiguity_summary.json").write_text(
            json.dumps({k: clean(v) for k, v in summaries.items()}, indent=1),
            encoding="utf-8")
        print(f"wrote {OUT/'ambiguity_summary.json'}")
    print(f"total wall {time.time() - T0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
