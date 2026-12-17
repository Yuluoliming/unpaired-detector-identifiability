"""Anchor fit v2: data-driven TRUTH mixture instead of a hand-made one.

WHY v2 EXISTS
-------------
v1 generated its truth sample with `lorentz_boost_dimuon(pt ~ U(3,260),
y ~ U(-2.6,2.6), eta_cm ~ N(0, 1.2))`. Two of those choices are not physical:

  * the CM decay angle of a two-body resonance decay is ISOTROPIC, i.e. uniform
    in cos(theta_cm), which is a MUCH broader eta_cm distribution than N(0,1.2).
    Beam-aligned decays give soft muons, where the relative pT error is largest,
    so the decay-angle mixture directly sets the mass resolution.
  * the dimuon pT spectrum is not flat between 3 and 260 GeV.

Fitting on that mixture produced per-reco-bin agreement of 0.96-1.06 while the
truth-free forward closure showed the width 1.2-1.8x too large. The model was
never the whole story: the calibration mixture was wrong.

v2 therefore takes the truth kinematics **from the real data**: each observed
pair contributes (pT_pair, y_pair, phi_pair) and its decay configuration
(eta1_cm = 0.5*(eta1-eta2), phi1_cm = wrap(phi1-phi_pair)); the pair is then
rebuilt at the exact PDG mass. The response is fitted at exactly the kinematics
that later validation will test, which removes the mixture mismatch by
construction.

The residual model, objective (core width per reco bin vs the measured anchor),
optimiser and bounded/ladder parameterisation are unchanged from v1.

Run:
  python code/ml/fit_anchors_v2.py --regions jpsi,psi2s,ups1s --tag v2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from otus_core import rebuild_at_mass_4vec  # corrected inverse boost
from ml.fastsim import pair_observables  # noqa: E402
from ml import fsr as fsr_mod  # noqa: E402
from ml import prior_fiducial  # noqa: E402
from ml.neural_response import NeuralResponse, dimuon_mass, reco_fourvec, soft_core_sigma  # noqa: E402
from ml.shape_objective import (load_position_targets,  # noqa: E402
                               load_shape_targets)

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA, N_PT = len(ETA_EDGES) - 1, len(PT_EDGES) - 1
DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
_SUFFIX = os.environ.get("ANCHOR_SUFFIX", "")
KIN_SPLIT = os.environ.get("KIN_SPLIT", "all")
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / f"anchor_mass_hists{_SUFFIX}.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
N_PAIRS = 200_000
W_MU = 1.0     # weight of the peak-position term
MU_ERR = 0.045  # scale the position term is normalised by, GeV.
                # 0.045 reproduces the old (over-weak) behaviour;
                # 0.002 is the anchor fit's actual position precision
W_SKEW = 0.0   # penalty on the squared skewness of the residual, per bin
W_MEAN = 0.0   # weight of the mean-residual hinge
MEAN_LIMITS = (0.020, 0.002, 0.002)  # |mean residual| allowed, per dimension
KIN_CAP = 500_000



# --------------------------------------------------------------------------
# DATA HYGIENE GATE
# The extrapolation study trains on J/psi + Z and must never see Upsilon data.
# Any claim about a held-out region is only meaningful if that region's anchors
# never entered the loss AND its kinematics were never loaded. This guard makes
# a leak a hard error instead of a silent one.
# --------------------------------------------------------------------------
HELD_OUT = ("ups1s",)


def enforce_hygiene(regions: list[str], allow_heldout: bool) -> None:
    leaked = [r for r in regions if r in HELD_OUT]
    if leaked and not allow_heldout:
        raise SystemExit(
            f"DATA HYGIENE VIOLATION: {leaked} are held out for the extrapolation "
            f"study and must not participate in training.\n"
            f"Train on J/psi + Z (and optionally psi(2S), which is an "
            f"interpolation target), then evaluate on {HELD_OUT}.\n"
            f"If you really want an ablation that trains on a held-out region, "
            f"pass --allow-heldout and its results can never be quoted as an "
            f"extrapolation.")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_kinematics(m_lo, m_hi):
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if KIN_SPLIT != "all":
                eid = z["event_id"]
                want_train = KIN_SPLIT == "train"
                sel = sel & (((eid % 2) == 0) == want_train)
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            tot += int(sel.sum())
        if tot >= KIN_CAP:
            break
    return {k: np.concatenate(v) for k, v in acc.items()}


class TruthMixture:
    """Fixed bootstrap of the observed pair kinematics -> exact-mass truth pairs."""

    def __init__(self, region: str, n: int, seed: int, device, fsr_kernel=None):
        edges = np.load(HISTS)[f"m_edges_{region}"]
        kin = load_kinematics(float(edges[0]), float(edges[-1]))
        rng = np.random.default_rng(seed)
        take = rng.integers(0, len(kin["pt1"]), size=n)
        obs = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                       kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
        m0 = RESONANCES[region].mass
        # CORRECTED: rebuild at the exact mass keeping the rest-frame decay angles
        # of the OBSERVED event. The old 0.5*(eta1-eta2) form is only valid for a
        # pair without a transverse boost; the median J/psi pair pT here is 26 GeV,
        # so it was wrong for essentially every event.
        mu1, mu2 = rebuild_at_mass_4vec(
            kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
            kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)
        if fsr_kernel is not None:
            mu1, mu2 = fsr_mod.dress_truth(mu1, mu2, fsr_kernel, region, rng)
        k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
        self.mass = m0
        self.n = n
        for tag, k in (("1", k1), ("2", k2)):
            setattr(self, f"pt{tag}", torch.as_tensor(k["pt"], dtype=torch.float32, device=device))
            setattr(self, f"eta{tag}", torch.as_tensor(k["eta"], dtype=torch.float32, device=device))
            setattr(self, f"phi{tag}", torch.as_tensor(k["phi"], dtype=torch.float32, device=device))
        self.q = {
            "1": torch.ones(n, dtype=torch.float32, device=device),
            "2": -torch.ones(n, dtype=torch.float32, device=device),
        }
        # regression guard: the rebuilt pairs must sit exactly at m0. If this
        # ever grows, the inverse boost has broken again.
        mo = pair_observables(np.asarray(k1["pt"]), np.asarray(k1["eta"]), np.asarray(k1["phi"]),
                              np.asarray(k2["pt"]), np.asarray(k2["eta"]), np.asarray(k2["phi"]))
        self.truth_mass_dev = float(np.max(np.abs(np.asarray(mo["m"]) - m0)))


def prior_fiducial_mask(arr):
    """Single-muon acceptance mask for an unpacked prior array."""
    return prior_fiducial.fiducial_mask(arr["pt1"], arr["eta1"],
                                       arr["pt2"], arr["eta2"])


def prior_fiducial_build_grid(data_pt, mode, legacy_max=30.0):
    """Wrapper kept local so the reweighting grid has one implementation."""
    return prior_fiducial.build_rw_grid(data_pt, mode, legacy_max=legacy_max)


class PriorTruth:
    """Truth sample taken DIRECTLY from the physics prior (z-space).

    This is the z-space training mode: the truth kinematics come from the
    generator (Madgraph+Pythia for Z, Pythia `Onia:all(3S1)` for the quarkonia),
    not from the observed data. The two modes answer different questions:

      data mode   : does the response close when the truth follows the DATA's
                    kinematics? (acceptance already folded in, so the response
                    is the only unknown)
      prior mode  : does the response close when the truth follows the
                    generator? Any residual mismatch is then the trigger
                    acceptance, which the response cannot absorb.

    `truth_mass_dev` is not zero here by construction: the Z prior legitimately
    peaks 0.435% below the PDG mass because of QED final-state radiation.
    """

    def __init__(self, region: str, n: int, seed: int, device,
                 prior_npz=None, prior_fiducial=False, rw_grid="legacy"):
        zp = Path(prior_npz) if prior_npz else (
            Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz")
        with np.load(zp) as z:
            keys = [k for k in z.files if k.startswith(f"{region}__")]
            if not keys:
                raise KeyError(f"no prior for {region} in {zp}")
            arr = {k.split("__")[1]: z[k].astype(np.float64) for k in keys}
        if prior_fiducial:
            keep = prior_fiducial_mask(arr)
            if not keep.any():
                raise SystemExit(f"no {region} prior events survive the acceptance selection")
            arr = {k: v[keep] for k, v in arr.items()}
        rng = np.random.default_rng(seed)
        take = rng.integers(0, arr["pt1"].size, size=n)
        self.mass = float(np.median(arr["m"][take]))
        self.n = n
        for tag in ("1", "2"):
            for col in ("pt", "eta", "phi"):
                setattr(self, f"{col}{tag}",
                        torch.as_tensor(arr[f"{col}{tag}"][take],
                                        dtype=torch.float32, device=device))
        self.q = {"1": torch.as_tensor(arr["q1"][take], dtype=torch.float32, device=device),
                  "2": torch.as_tensor(arr["q2"][take], dtype=torch.float32, device=device)}
        self.truth_mass_dev = float(np.max(np.abs(arr["m"][take]
                                                  - RESONANCES[region].mass)))


class PriorReweightedTruth(PriorTruth):
    """Prior truth, importance-reweighted to the DATA's acceptance.

    The generator prior is physical but covers the wrong kinematics: measured
    median pair pT is 2.05 GeV for the Pythia J/psi prior against 26.08 GeV in
    this trigger stream, a factor 12.7. Training on the raw prior leaves every
    high-pT anchor bin without truth events, so those bins are never calibrated
    and the closure collapses to 1/36.

    Reweighting in pair pT keeps the generator's PHYSICS (the shape it was built
    to provide) and takes only the ACCEPTANCE from the data. This must be stated
    wherever the result is quoted: the truth is then no longer purely generator
    level. Z needs no reweighting (ratio 0.97); the quarkonia need 4-13x.
    """

    def __init__(self, region: str, n: int, seed: int, device,
                 prior_npz=None, prior_fiducial=False, rw_grid="legacy"):
        zp = Path(prior_npz) if prior_npz else (
            Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz")
        with np.load(zp) as z:
            arr = {k.split("__")[1]: z[k].astype(np.float64)
                   for k in z.files if k.startswith(f"{region}__")}
        if prior_fiducial:
            keep = prior_fiducial_mask(arr)
            if not keep.any():
                raise SystemExit(f"no {region} prior events survive the acceptance selection")
            arr = {k: v[keep] for k, v in arr.items()}
        edges = np.load(HISTS)[f"m_edges_{region}"]
        kin = load_kinematics(float(edges[0]), float(edges[-1]))
        # load_kinematics has no "pt" key: the pair pT must be built from the
        # two muons (KeyError: 'pt' the first time round).
        d_obs = pair_observables(kin["pt1"], kin["eta1"], kin["phi1"],
                                 kin["pt2"], kin["eta2"], kin["phi2"])
        grid = prior_fiducial_build_grid(d_obs["pt"], rw_grid, legacy_max=30.0)
        hp, _ = np.histogram(arr["pt"], bins=grid)
        hd, _ = np.histogram(d_obs["pt"], bins=grid)
        # ratio with a floor so empty prior bins do not become infinite weights
        ratio = (hd + 1.0) / (hp + 1.0)
        idx = np.clip(np.searchsorted(grid, arr["pt"], side="right") - 1,
                      0, grid.size - 2)
        w = ratio[idx]
        w = w / w.sum()
        rng = np.random.default_rng(seed)
        take = rng.choice(arr["pt1"].size, size=n, p=w)
        self.mass = float(np.median(arr["m"][take]))
        self.n = n
        for tag in ("1", "2"):
            for col in ("pt", "eta", "phi"):
                setattr(self, f"{col}{tag}",
                        torch.as_tensor(arr[f"{col}{tag}"][take],
                                        dtype=torch.float32, device=device))
        self.q = {"1": torch.as_tensor(arr["q1"][take], dtype=torch.float32, device=device),
                  "2": torch.as_tensor(arr["q2"][take], dtype=torch.float32, device=device)}
        self.truth_mass_dev = float(np.max(np.abs(arr["m"][take]
                                                  - RESONANCES[region].mass)))


def sample_bins_v2(model, tm: TruthMixture, out_of_grid="clamp"):
    # Sample the two muons jointly so an optional pair-level common mode is
    # shared.  With common_dim=0 this reduces exactly to the old independent
    # per-muon draws.
    abc1, abc2, _ = model.sample_pair(
        torch.log(tm.pt1.clamp_min(1e-3)), tm.eta1, tm.q["1"],
        torch.log(tm.pt2.clamp_min(1e-3)), tm.eta2, tm.q["2"])
    aa = [abc1[:, 0], abc2[:, 0]]
    bb = [abc1[:, 1], abc2[:, 1]]
    cc = [abc1[:, 2], abc2[:, 2]]
    p1 = reco_fourvec(tm.pt1, tm.eta1, tm.phi1, aa[0], bb[0], cc[0])
    p2 = reco_fourvec(tm.pt2, tm.eta2, tm.phi2, aa[1], bb[1], cc[1])
    m = dimuon_mass(*p1, *p2)
    pt1r = tm.pt1 * (1 + aa[0]); pt2r = tm.pt2 * (1 + aa[1])
    eta1r = tm.eta1 + bb[0]; eta2r = tm.eta2 + bb[1]
    abseta = 0.5 * (eta1r.abs() + eta2r.abs())
    apt = 0.5 * (pt1r + pt2r)
    ie = torch.bucketize(abseta, torch.as_tensor(ETA_EDGES, dtype=torch.float32, device=m.device)) - 1
    ip = torch.bucketize(apt, torch.as_tensor(PT_EDGES, dtype=torch.float32, device=m.device)) - 1
    ie = ie.clamp(0, N_ETA - 1); ip = ip.clamp(0, N_PT - 1)
    flat = ie * N_PT + ip
    if out_of_grid == "drop":
        outside = ((abseta >= ETA_EDGES[-1]) | (apt < PT_EDGES[0]) |
                   (apt >= PT_EDGES[-1]))
        flat = torch.where(outside, torch.full_like(flat, -1), flat)
    return m, flat, ((aa[0], bb[0], cc[0]), (aa[1], bb[1], cc[1]))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default="jpsi,psi2s,ups1s")
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-pairs", type=int, default=N_PAIRS)
    ap.add_argument("--sig-hi-a", type=float, default=0.06,
                    help="cap on sigma(dpt/pt)")
    ap.add_argument("--sig-hi-bc", type=float, default=0.35,
                    help="cap on sigma(deta) and sigma(dphi). The physical "
                         "angular resolution is ~1e-4, so 0.35 leaves three "
                         "orders of magnitude of unphysical headroom")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ftail", type=float, default=0.12,
                    help="cap on the total tail weight. The J/psi anchor width "
                         "prefers ~0 (see results/ml/tail_sensitivity.json): the "
                         "default 0.12 widens sigma_m by 9.5%%, which is the whole "
                         "10%% closure tolerance.")
    ap.add_argument("--mu-err", type=float, default=0.045,
                    help="GeV scale for the peak-position term; the anchor "
                         "fit resolves the position to about 0.002 GeV, and "
                         "0.045 (the old default) makes the term 20x weaker")
    ap.add_argument("--w-mean", type=float, default=0.0,
                    help="weight of the hinge on |mean residual|; borrowed "
                         "from the OTUS fork's mean_residual_limits")
    ap.add_argument("--mean-limit-bc", type=float, default=2e-3,
                    help="allowed |mean residual| in eta and phi")
    ap.add_argument("--w-skew", type=float, default=0.0,
                    help="penalty weight on the squared residual skewness")
    ap.add_argument("--components", type=int, default=3,
                    help="mixture components; 1 makes the response a single "
                         "Gaussian per muon, which cannot spread its scale "
                         "across kinematics")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--common-dim", type=int, default=0,
                    help="pair-level shared offset dimension; 0 = old per-muon model")
    ap.add_argument("--common-hidden", type=int, default=32)
    ap.add_argument("--init-checkpoint", default="",
                    help="load base weights from an existing checkpoint (strict=False)")
    ap.add_argument("--freeze-base", action="store_true",
                    help="train only common_net; requires --common-dim > 0")
    ap.add_argument("--truth-source",
                    choices=["data", "prior", "prior_rw"], default="data",
                    help="where the TRUTH kinematics come from: observed data "
                         "(acceptance folded in) or the MG5+Pythia prior")
    ap.add_argument("--truth-override", default="",
                    help="per-region truth source, e.g. 'z=prior'. Needed because "
                         "the boost-to-PDG truth construction ERASES the QED "
                         "final-state-radiation shift, which is physics for the Z "
                         "and would otherwise be absorbed as a momentum-scale bias.")
    ap.add_argument("--fsr-kernel", default=None,
                    help="optional FSR kernel JSON; applies to data-mode TruthMixture only")
    ap.add_argument("--prior-npz", default=None,
                    help="prior npz for --truth-source prior/prior_rw "
                         "(default: work/zpriors/dimuon_zprior.npz)")
    ap.add_argument("--prior-fiducial", action="store_true",
                    help="apply the make_pairs single-muon acceptance to prior truth")
    ap.add_argument("--prior-out-of-grid", choices=("clamp", "drop"), default="clamp",
                    help="prior-side cell treatment in ensemble_bias only")
    ap.add_argument("--rw-grid", choices=("legacy", "wide"), default="legacy",
                    help="pair-pT reweighting grid for prior_rw (default: legacy 0-30)")
    ap.add_argument("--sim-out-of-grid", choices=("clamp", "drop"), default="clamp",
                    help="drop simulated pairs outside the anchor grid instead of "
                         "clamping them; prior truth only")
    ap.add_argument("--allow-heldout", action="store_true",
                    help="permit training on HELD_OUT (ablation only; "
                         "such a model must never be quoted as an extrapolation)")
    args = ap.parse_args()
    prior_fiducial.validate_sim_out_of_grid(args.truth_source, args.sim_out_of_grid)
    t0 = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    enforce_hygiene(regions, args.allow_heldout)
    targets = load_shape_targets()
    _pos = load_position_targets()
    pmap = {}
    for (region, ie, ip), v in _pos.items():
        # a slice must not be in both maps: the shape target already carries mu
        if region in regions and (region, ie, ip) not in targets:
            pmap.setdefault(region, {})[ie * N_PT + ip] = v
    tmap = {}
    for (region, ie, ip), v in targets.items():
        if region in regions:
            tmap.setdefault(region, {})[ie * N_PT + ip] = {
                "sigma": v["sigma"], "mu": v["mu"]}
    n_shape = sum(len(v) for v in tmap.values())
    n_pos = sum(len(v) for v in pmap.values())
    print(f"device={device}  regions={regions}  shape bins={n_shape}  "
          f"position-only bins={n_pos}")
    # Loud failure: a requested region that contributes NOTHING used to be
    # skipped silently, and the pipeline kept advertising a training set it was
    # not using (the Z case: 0 shape bins, no warning, paper claimed J/psi+Z).
    dead = [r for r in regions if not tmap.get(r) and not pmap.get(r)]
    if dead:
        raise SystemExit(
            f"REQUESTED BUT UNUSABLE: {dead} produced zero training bins. "
            f"Refusing to train on a different set than the one asked for.")

    fsr_kernel = fsr_mod.load_kernel(args.fsr_kernel) if args.fsr_kernel else None
    truths = {}
    for r in regions:
        _MAKE = {"data": TruthMixture, "prior": PriorTruth,
                 "prior_rw": PriorReweightedTruth}
        _ovr = dict(kv.split("=", 1) for kv in args.truth_override.split(",") if "=" in kv)
        src = _ovr.get(r, args.truth_source)
        make = _MAKE[src]
        _kw = {"fsr_kernel": fsr_kernel} if (src == "data" and fsr_kernel) else {}
        if src in ("prior", "prior_rw"):
            _kw.update(prior_npz=args.prior_npz,
                       prior_fiducial=args.prior_fiducial,
                       rw_grid=args.rw_grid)
        truths[r] = make(r, args.n_pairs, seed=1000, device=device, **_kw)
        print(f"  {r}: {args.n_pairs:,} truth pairs from {src}, "
              f"mass dev {truths[r].truth_mass_dev:.2e} GeV")

    global MU_ERR, W_SKEW, W_MEAN, MEAN_LIMITS
    MU_ERR = float(args.mu_err)
    W_SKEW = float(args.w_skew)
    W_MEAN = float(args.w_mean)
    MEAN_LIMITS = (0.020, float(args.mean_limit_bc), float(args.mean_limit_bc))
    # the component count is defined by the scale ladder, not by n_components; build a
    # ladder of the requested size so the flag actually does something
    n_comp = max(1, int(args.components))
    ladder = tuple(1.0 + 0.5 * i for i in range(n_comp))
    sig_hi = (args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc)
    model = NeuralResponse(n_components=n_comp, sig_hi=sig_hi,
                           scale_ladder=ladder,
                           common_dim=args.common_dim,
                           common_hidden=args.common_hidden).to(device)
    if model.k != n_comp:
        raise RuntimeError(f"requested {n_comp} components but built {model.k}")
    if args.init_checkpoint:
        raw = torch.load(args.init_checkpoint, map_location=device)
        state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"  loaded base {args.init_checkpoint}: missing={len(missing)} "
              f"unexpected={len(unexpected)}")
        if missing:
            print(f"  missing keys (expected for common_net): {missing[:4]}")
    if args.freeze_base:
        if args.common_dim <= 0:
            raise SystemExit("--freeze-base requires --common-dim > 0")
        for name, p in model.named_parameters():
            if not name.startswith("common_net."):
                p.requires_grad_(False)
    with torch.no_grad():
        model.f_tail_max.fill_(args.ftail)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    def loss_fn():
        total = torch.zeros((), device=device); used = 0; det = {}
        for region, tm in truths.items():
            want = tmap.get(region) or {}
            pwant = pmap.get(region) or {}
            if not want and not pwant:
                continue
            m, flat, resid = sample_bins_v2(model, tm,
                                            out_of_grid=args.sim_out_of_grid)
            for b, tgt in want.items():
                sel = flat == b
                n = int(sel.sum())
                if n < 1500:
                    continue
                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                rr = torch.log(s_ / sm)
                # normalise the position by its own precision, not by the width: with
                # sigma ~ 45 MeV and a position known to ~2 MeV the constraint was 20x
                # too weak, which is why the fit could buy width with a skewed tail
                dm = (mu - tgt["mu"]) / MU_ERR
                total = total + rr * rr + W_MU * dm * dm
                if W_SKEW > 0:
                    for comps in resid:
                        r = comps[0][sel]
                        sd = r.std().clamp_min(1e-12)
                        sk = torch.mean(((r - r.mean()) / sd) ** 3)
                        total = total + W_SKEW * sk * sk
                if W_MEAN > 0:
                    for comps in resid:
                        for comp, lim in zip(comps, MEAN_LIMITS):
                            excess = (comp[sel].mean().abs() - lim).clamp_min(0.0)
                            total = total + W_MEAN * excess * excess
                used += 1
                det[region, b] = (float(s_.detach()), sm, n, float(mu.detach()),
                                  tgt["mu"])
            # position-only slices: the resonance constrains the momentum scale,
            # not the resolution (see shape_objective.POSITION_ONLY_REGIONS)
            for b, tgt in pwant.items():
                sel = flat == b
                n = int(sel.sum())
                if n < 1500:
                    continue
                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                dm = (mu - tgt["mu"]) / MU_ERR
                total = total + W_MU * dm * dm
                used += 1
                det[region, b] = (float(s_.detach()), sm, n, float(mu.detach()),
                                  tgt["mu"])
        return total, used, det

    best = (1e9, None)
    best_step = 0
    history = []
    for step in range(1, args.steps + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        loss, used, _ = loss_fn()
        if used == 0:
            print("no bins; abort", file=sys.stderr); return 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        f = float(loss.detach())
        if not np.isfinite(f):
            print(f"non-finite at {step}; stop"); break
        history.append({"step": step, "loss": f, "bins": int(used)})
        if f < best[0]:
            best = (f, {k: v.clone() for k, v in model.state_dict().items()})
            best_step = step
        if step == 1 or step % 100 == 0:
            print(f"  step {step:4d} loss={f:.5f} bins={used} t={time.time()-t0:.0f}s", flush=True)

    if best[1]:
        model.load_state_dict(best[1])
    (OUT / f"fit_history_{args.tag}.json").write_text(json.dumps({
        "tag": args.tag, "steps": args.steps, "best_step": best_step,
        "best_train_loss": float(best[0]) if best[1] else None,
        "selection": "lowest training loss; no validation split and no early stopping",
        "history": history}, indent=1), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(),
                "arch": {"n_components": model.k, "hidden": model.hidden,
                         "n_layers": 3,
                         "sig_hi": [args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc],
                         "common_dim": model.common_dim,
                         "common_hidden": model.common_hidden,
                         "common_max": model.common_max.tolist(),
                         "init_checkpoint": args.init_checkpoint,
                         "freeze_base": bool(args.freeze_base)}},
               OUT / f"neural_response_{args.tag}.pt")

    model.eval()
    with torch.no_grad():
        loss, used, det = loss_fn()
    print(f"\nFINAL loss={float(loss):.5f} bins={used} "
          f"rms_log_ratio={np.sqrt(float(loss)/max(used,1)):.4f}")
    Eb, Pb = ETA_EDGES, PT_EDGES
    for (region, b), (s, sm, n, mu_s, mu_m) in sorted(det.items()):
        ie, ip = b // N_PT, b % N_PT
        print(f"  {region:7s} |eta| {Eb[ie]:.1f}-{Eb[ie+1]:.1f} "
              f"pT {Pb[ip]:5.1f}-{Pb[ip+1]:6.1f} sim={s*1000:8.2f} "
              f"meas={sm*1000:8.2f} ratio={s/sm:6.3f} "
              f"mu_sim={mu_s:.5f} mu_meas={mu_m:.5f}")
    # record what was ACTUALLY used, split by kind: a single "anchor_bins"
    # number hid the fact that the Z contributed only position constraints.
    rep = {"regions": regions, "shape_bins_available": n_shape,
           "position_bins_available": n_pos, "bins_used": used,
           "final_loss": float(loss),
           "rms_log_ratio": float(np.sqrt(float(loss)/max(used,1))),
           "truth_from_data": args.truth_source == "data",
        "truth_source": args.truth_source, "n_pairs": args.n_pairs,
           "common_dim": model.common_dim, "common_hidden": model.common_hidden,
           "freeze_base": bool(args.freeze_base),
           "init_checkpoint": args.init_checkpoint,
           "sig_hi_a": args.sig_hi_a, "steps": args.steps,
           "best_step": best_step,
           "selection": "lowest training loss; no validation split and no early stopping",
           "history_file": f"fit_history_{args.tag}.json",
           "truth_mass_dev_GeV": {r: truths[r].truth_mass_dev for r in truths},
           "w_mu": W_MU,
           "per_bin": [{"region": k[0], "ieta": k[1] // N_PT, "ipt": k[1] % N_PT,
                        "sigma_sim": v[0], "sigma_meas": v[1], "n_sim": v[2],
                        "mu_sim": v[3], "mu_meas": v[4]}
                       for k, v in sorted(det.items())],
           "wall_s": round(time.time() - t0, 1)}
    (OUT / f"fit_report_{args.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/f'neural_response_{args.tag}.pt'}  wall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
