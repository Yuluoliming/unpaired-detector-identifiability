"""Build the English EXPLAIN_en.md and en/explain_plots_en.ipynb (detailed)."""

from __future__ import annotations

from pathlib import Path

from render_docs import build_markdown, build_notebook
import run_catalogue

OUT = Path(__file__).resolve().parent
EN = OUT / "en"

INTRO = """# plots1006 (English) — OTUS status figures, explained in detail

**What the project is.** We train a single **mass-blind** sliced-Wasserstein
autoencoder on **real CMS 2012 open data** (opposite-sign dimuons in the J/psi and Z
windows) together with MadGraph5+Pythia8 theory priors. The model is bidirectional:
a **decoder** z -> x acts as a fast simulator, an **encoder** x -> z acts as an
unfolding. The two samples are never paired event by event, so every training signal
is a functional of the two **marginal** distributions. The same trained object must
then transfer **zero-shot** to the Upsilon(1S/2S/3S) family, which never enters
training, tuning, checkpoint selection or metric design - that is the exam for
"did it learn the detector response itself?".

**The three research questions.**

| RQ | question | current answer |
|---|---|---|
| RQ1 identification | does the stochastic channel carry the detector resolution, or does the deterministic mean map fake it? | **negative, now with a narrow theorem**: unrestricted marginal matching generally fails to identify the (mean map, noise kernel) split. Workaround: supply the kernel externally. |
| RQ2 transfer | does one shared mass-blind response predict a resonance excluded from training, in position *and* width? | **split**: positions transfer (+20.5/+4.1/+6.0 MeV), widths do not (235-299 MeV vs the 84.4 MeV reference), and the width failure is located in the mean map's pair-pT extrapolation. |
| RQ3 inversion | does the same object unfold x -> z per event with calibrated uncertainty? | **negative so far**: 0.9843 against identity 1.0000 and oracle 0.8099; 68% coverage 0.0565 against a calibrated null of 0.6387. |

**The one-sentence reason it fails.** The model is `x = M(z) + eps`; any objective
built only from the two marginals is exactly invariant under the measure-preserving
re-mixing `(M, p_eps) -> (M o T, p_eps o T)` with `T#sigma = sigma`, so nothing in the
data says how the total variance should be shared between the mean map and the noise.
Figure 2 is the whole argument in one picture; figure 3 shows the same identity on
real numbers.

**How to use this notebook.** Cells 1-3 set up. The section after the run catalogue is
the figure walk-through: each figure has a short "what to look at" note followed by
the picture. The **run catalogue** explains what every training arm actually tested,
with the single controlled variable, the pre-declared criteria and the measured
outcome. The technical appendix at the end lists the model, loss, schedules, data
splits and the enforced contracts.

**Labels.** Every number is `artifact-measured` (taken from a retained artifact) unless
it says `source-verified` (read in code or config), `hypothesis` or `proposal`. The
authoritative record is `memory.md`; this folder is a discussion snapshot dated
2026-10-06.
"""

TECH_APPENDIX = """## Technical appendix

### Model

One shared `JointDimuonAutoencoder` serves both resonances; encoder and decoder share a
single mass-blind parameter set. Each direction is a short **conditional residual flow
in cylindrical coordinates** `[log pT-, eta-, phi-, log pT+, eta+, phi+]`:

- each flow step takes a physics-conditioned network (MLP: `Linear + LayerNorm +
  activation`) and predicts **18 numbers**: 6 bounded mean residuals, 6 Gaussian-core
  `log sigma` and 6 Student-t tail `log sigma`;
- the mean residuals are clamped by per-coordinate limits; the noise is a Gaussian core
  plus a heavy tail whose amplitude has a per-coordinate floor;
- azimuth is transported on `S^1`; energies are reconstructed on the muon mass shell;
- the trained 4x256 configuration carries **830,536 parameters** (415,268 per direction,
  4 hidden layers of 256 units, 2 flow steps, 3.32 MB of float32 weights);
- an optional **physics kernel** replaces the learned amplitude: an eta-binned,
  pT-dependent resolution law `r = sqrt(a(eta)^2 + (b(eta) pT)^2)`, or the linear form
  `offset + slope * max(0, pT - knee)`, optionally frozen (`freeze_noise_amplitude:
  true`) so that only the mean map trains in the stochastic stages.

### Objective

```
loss = beta * x_reco + lamb * z_prior + tau * x_sim   (+ optional anchors)
```

- `x_reco`: cycle reconstruction `encode(decode(x)) ~ x`, a paired MSE that carries both
  maps' noise multipliers - this is the term that drives a learned `sigma -> 0`;
- `z_prior`: the latent marginal matches the theory prior (sliced-Wasserstein / W1);
- `x_sim`: the decoded marginal matches the CMS data;
- optional first-class extras: `sliced_mass_w1` (pT-sliced conditional mass, Run H) and
  the strictly proper Gaussian log score at weight `kappa` (Run_H_SR);
- `Asserted by contract`: the explicit pair-mass coordinate (feature index 8 of the 14-D
  condition vector) is masked out of both maps; no region may carry a nonzero mass
  anchor unless it declares `allow_mass_anchor`; an anchored stage may not switch either
  map's noise off.

### Training protocol

- Three stages in the Run H family: **20 / 80 / 80 epochs**, noise multipliers
  `0/0 -> 1.0/0.25 -> 1.0/0.5`, encoder and decoder on the same schedule;
- validation is **deterministic** (all-zero noise multipliers, 8192 events), so the
  selected checkpoint is usually the stage-1 warmup;
- the selection score is a normalised target score with no hard gates (gates were
  removed in the 2026-09 refactor; earlier arms had pass/fail gates and penalties);
- the decoder is evaluated at its **native** multipliers for physics readouts and at
  zero noise for the mean-map decomposition - both are reported, never mixed;
- one GPU arm is 180 epochs in ~4.6-5 h at ~3.2 GiB peak on an RTX 4080 Laptop; the four
  grid arms co-resident on one HPC3 GPU (96 GiB) peak at 3.27 GiB each.

### Data

- detector level: CMS 2012 open-data opposite-sign dimuons; locked splits, legacy-prior
  group 2,899,563 detector-level and 71,659 truth-level J/psi events, 4,207,696
  detector-level and 800,000 truth-level Z events;
- honest component-aware group: 501,317 truth-level J/psi and 401,718 truth-level Z over
  the same detector stream;
- truth level: MadGraph5 + Pythia8, lepton QED FSR enabled, MPI and hadronisation
  disabled, post-shower stable bare muons;
- two J/psi prior regimes exist and must be quoted with every in-domain number: the
  legacy **hand-smeared** prior (required extra smearing 12.2 MeV, its own std 26.25 MeV)
  and the **honest** component-aware prior (requirement 30.0 MeV) - a factor 2.46;
- the Upsilon readout uses a sideband-derived continuum-reweighted evaluation prior;
- a `check_data_layout.py --all` check resolves every config's priors with both
  resolvers and checks the HDF5 datasets before any run (34 configs, 0 problems on the
  host as of 2026-10-05).

### The paired-data plan (2026-10-06 decisions)

- local `data/legacy/ppzee.hdf5`: 331,699 electron truth/reco pairs plus 160,000 test
  pairs - usable immediately for method-level tests, but the final state is wrong for a
  dimuon response;
- CMS record 12353 (2012 DYJetsToLL reduced NanoAOD, 30,458,871 events, 8.6 GiB) carries
  `Muon_genPartIdx` and both Muon/GenPart four-vectors -> extract a Z -> mumu paired
  sample; the education-format conversion must be audited;
- CMS record cms-7744 (2012 DYToMuMu 6-15 GeV AODSIM, 2,900,587 events, 836.8 GiB)
  covers the Upsilon momentum range but is continuum, not a resonance;
- Delphes self-generation (MG5 -> Pythia8 -> retained HepMC2 -> Delphes) supplies
  low-mass control and **fixed-truth replays** (1000 events x 64 detector seeds per
  region) needed for mean/noise decomposition;
- boundary: real collision data has no readable truth partner; simulated pairing used for
  **evaluation** keeps training unpaired, and any use in training or calibration must be
  labelled simulation-assisted.
"""

SECTIONS: list[tuple[str, str, list[str]]] = [
    (
        "01_summary_scorecard.png",
        "Figure 1 - what works, what does not",
        [
            "**Works (1), top left - peak positions.** The model is mass-blind (the mass "
            "coordinate is masked out and the mask is enforced by a contract test), yet it "
            "places the never-trained Upsilon(1S/2S/3S) peaks at **+20.5 / +4.1 / +6.0 MeV** "
            "(A2frozen stage-3 best), well inside the +/-30 MeV band.",
            "**Fails (1), top right - widths.** Decoded widths 236 / 278 / 290 MeV against "
            "the 84.42 +/- 3.12 MeV reference: a factor 2.8-3.4. The band shown with the "
            "model average is our own fit, and the 96 +/- 2 MeV line is the CMS all-eta "
            "value from arXiv:1012.5545.",
            "**Fails (2), bottom left - per-event inversion.** On the only paired bench "
            "(ppzee, 160,000 held-out pairs) our encoder reads 0.9843 against identity "
            "1.0000 and the oracle 0.8099: 1.6% better than doing nothing. Upstream OTUS "
            "is 3.3304 on the same events.",
            "**Fails (3), bottom right - uncertainty calibration.** 68% coverage is 0.0565 "
            "against a finite-draw calibrated null of 0.6387; pull width 20.40 against 1.05. "
            "The posterior mean is unbiased but the posterior is an order of magnitude too "
            "narrow.",
            "Read: **the mean response is real, the resolution is not learned.**",
        ],
    ),
    (
        "02_identifiability_counterexample.png",
        "Figure 2 - why it fails: one marginal, two physics",
        [
            "This is the core explanatory figure and it needs **no real data** - it is pure "
            "mathematics, and it is a falsifiable counterexample rather than a claim about "
            "all unpaired methods.",
            r"Write the decoder as $x = a\,z + \sqrt{V-a^2}\,\varepsilon$ with "
            r"$z\sim N(0,1)$, $\varepsilon\sim N(0,1)$, $V=1$.",
            "**(1) left:** every $|a|\\le\\sqrt{V}$ gives the **identical** $N(0,V)$ marginal. "
            "Overlaid, the three curves are indistinguishable.",
            "**(2) middle:** the conditional structures are completely different. At $a=1$ "
            "all the resolution sits in the mean map (zero noise); at $a=0$ the mean map is "
            "an identity and all the resolution sits in the noise.",
            "**(3) right:** the only conserved quantity is the total "
            r"$Var(x)=Var(M(z))+E[\sigma^2]$; how the two share it is exactly what the "
            "marginal data do not constrain.",
            "Consequence: this is not a capacity or loss-engineering problem - the information "
            "is absent from the data. Every marginal objective is invariant under the "
            r"re-mixing $T$ with $T_\#\sigma=\sigma$.",
            "There are only four ways back to identification: paired data, a structurally "
            "constrained mean map, a supplied kernel, or an injectivity condition.",
        ],
    ),
    (
        "03_variance_budget.png",
        "Figure 3 - the variance budget on real numbers",
        [
            "**(1) left:** separating the two channels at the D3b checkpoint gives a mean-map "
            "contribution of 17.6 MeV and a supplied-kernel contribution of 34.1 MeV; in "
            "quadrature 38.4 MeV, against 28.03 MeV of CMS data (the measured native value is "
            "38.9 MeV = 1.39x). **The excess is the kernel's own calibration**, not a mapping "
            "error.",
            "**(2) right:** the budget `target^2 - kernel^2` is **negative under all three "
            "readings** (-587 / -364 / -253 MeV^2). The kernel already exceeds the target, so "
            "there is no share left for the mean map - which is why 'let the mean map carry "
            "the width' loses before training starts.",
            "Convention warning: the supplied kernel implies 33.97 MeV = **1.43x** the adopted "
            "J/psi target of 23.81 MeV; and 84.42 MeV is the **Upsilon(1S)** reference (our "
            "own fit), never a J/psi number.",
            "Read: **the budget is already overspent; the problem is the kernel's calibration, "
            "not the split.**",
        ],
    ),
    (
        "04_noise_channel_dead.png",
        "Figure 4 - the noise channel is dead",
        [
            "**(1) left:** the decoded Upsilon(1S) width is 282 MeV, of which the noise channel "
            "contributes about 15 MeV; CMS requires 84 MeV. Switching the noise off entirely "
            "moves the 1S width by ~15 MeV out of 282 - the width is baked into the "
            "deterministic mean map.",
            "**(2) right:** the learned amplitudes collapse to their floors. The core scale is "
            "pinned at its 1e-3 floor and the tail scale falls from 8.1e-4 to 1.75e-4 (a "
            "factor 4.6).",
            "Mechanism (figure 2 in practice): the marginal objective is indifferent to the "
            "split, so the optimiser picks the cheapest representative - noise off, mean map "
            "absorbs everything.",
            "This is why the only working configuration **supplies** the kernel: it is not a "
            "preference, it is what the identifiability analysis forces.",
        ],
    ),
    (
        "05_refuted_mechanisms.png",
        "Figure 5 - five mechanisms, one failure",
        [
            "Five different attempted fixes, each with **pre-declared criteria** (so each is a "
            "falsifiable negative result rather than a post-hoc story): learned amplitude, "
            "cycle decoupled from the noise, heavier per-event weight, a z-space cycle, and a "
            "strictly proper scoring rule.",
            "All five FAIL, and they fail the same way: the width stays in the mean map, the "
            "conditional closure does not move, the latent KS never drops below the identity "
            "benchmark, and the score term sits on its floor with exactly zero amplitude "
            "gradient.",
            "So the loss side is exhausted: these are five independent discoveries of the same "
            "mathematical fact.",
            "Their classical antecedents - Neyman-Scott's variance-MLE collapse, blind "
            "deconvolution, observational equivalence, the measurement-error reliability ratio "
            "- turn 'we tried five things' into 'an instance of a 70-year-old "
            "non-identifiability'.",
        ],
    ),
    (
        "06_ood_pt_extrapolation.png",
        "Figure 6 - the OOD width failure is a pair-pT extrapolation artefact",
        [
            "Read directly from `outputs/cms_Joint/upsilon_map_spread/upsilon_map_spread.json` "
            "(the I6 audit: D3b best_model, zero noise, 20,000 1S events in six pair-pT "
            "quantiles).",
            "**(1) left:** in the lowest pair-pT bin the residual std is only 28 MeV (healthy); "
            "in the top sextile it reaches **373 MeV**. So the headline '214/235 MeV Upsilon "
            "width' is not a constant error - it is a collapse in an untrained kinematic "
            "region.",
            "**(2) middle:** the residual mean slides monotonically from +89 MeV to -164 MeV, "
            "changing sign near 4 GeV.",
            "**(3) right:** why extrapolation is unavoidable - the training regions sit at "
            "median muon pT 13.1 GeV (J/psi) and 41.0 GeV (Z), while Upsilon(1S) sits at "
            "4.67 GeV on the other side.",
            "Consequence: the fix must be a **pT-resolved constraint on the mean map** (the P3 "
            "redesign) or an externally supplied pT-dependent calibration - not another "
            "adjustment of the kernel's overall amplitude.",
        ],
    ),
    (
        "07_kernel_calibration.png",
        "Figure 7 - kernel calibration: half a success",
        [
            "**(1) left:** the knee law at 20 GeV hits both training regions at once: J/psi "
            "1.022 / 1.021 / 1.021 and Z 1.017 / 1.005 / 1.008 under three fit conventions. "
            "This is the hardest technical result behind the 'supplied kernel' configuration - "
            "one physics law satisfying two mass regions simultaneously.",
            "**(2) right:** the estimator convention is not aligned. The kernel has "
            "std 33.2 > robust 29.9, while the data have std 28.03 < robust 29.97. Calibrating "
            "on the robust width therefore overshoots the std by ~19% - which is exactly how "
            "the last readout's pre-declared band was written and why it 'failed'.",
            "Prediction for the unseen Upsilon(1S): 0.744x (std E) or 0.886x (std A) - both out "
            "of band, so a two-region calibration does not yet extrapolate to Upsilon; it needs "
            "verification in the Upsilon region.",
        ],
    ),
    (
        "08_decision_tree.png",
        "Figure 8 - what is running now and what decides the next step",
        [
            "**The only live experiment** is the four-arm grid on one HPC3 GPU: kneeStd / "
            "kneeStdA / kneeStdTail10 / kneeStdTail00. It varies two axes at once by design - "
            "the calibration target estimator (std E vs std A) and the kernel shape "
            "(tail_ratio 0.25 / 0.10 / 0.00).",
            "Prediction, written in one estimator: decoded std 30-36 MeV (currently 1.42x). "
            "**Pre-declared kill:** if the within-z width is demonstrably at its target while "
            "the decoded std will not fall below ~36 MeV, the estimator was never binding and "
            "the remaining object is the mean map's ~20 MeV residual.",
            "Three parallel lines: **get paired data** (ppzee now -> CMS record 12353 Z->mumu "
            "pilot -> Delphes low-mass plus fixed-truth replays), **write the paper now** "
            "(narrow theorem plus the five refuted mechanisms), and **fix the hard defects** "
            "(the 84 MeV provenance, the invalid FSR argument, the unusable default Delphes "
            "card).",
            "The filter at the bottom is the working rule: **every new experiment must supply "
            "an external ingredient or impose a structural constraint.** Transformer swaps, "
            "deeper flows and more loss tuning are all excluded by the measurements.",
        ],
    ),
]

NOTES = """## Number conventions and caveats

- Figures 1, 3, 4, 5 and 7 are artifact-measured 2026-10-06 snapshots; figure 2 is a
  synthetic mathematical example, and figure 6 reads a retained artifact directly.
- Figure 1 quotes the consolidated Upsilon-position table (+20.5 / +4.1 / +6.0 MeV). The
  paper draft `paper/main.tex` still carries an earlier subset (+21.6 / +2.9 / +6.3 MeV);
  the two readouts must be reconciled before submission.
- `84.42 +/- 3.12 MeV` is **our own** three-Gaussian fit to the CMS open-data Upsilon
  peak (`experiments/cms_upsilon/figures/cms_upsilon_fit_results.csv`), not an official
  CMS constant. Kernels fitted with that value as a target cannot be presented as an
  unseen-Upsilon resolution prediction.
- The statistical and systematic context (identity/floor references, conditional spread
  with a permutation control, the 85-92 MeV checkpoint spread) lives in `memory.md`,
  `docs/project_tree.md` v2 and `paper/FRAMING.md`.
- Regenerate everything with `python make_plots.py` (Chinese) and
  `python make_plots_en.py` (English).
"""


def main() -> None:
    EN.mkdir(parents=True, exist_ok=True)
    catalogue = run_catalogue.render("en")
    detailed_intro = INTRO + "\n\n---\n\n" + TECH_APPENDIX
    build_markdown(detailed_intro, SECTIONS, catalogue, NOTES, EN / "EXPLAIN_en.md")
    build_notebook(
        detailed_intro, SECTIONS, catalogue, NOTES, EN / "explain_plots_en.ipynb",
        "The cell below regenerates all eight English figures from any working "
        "directory (it locates `make_plots_en.py` itself); matplotlib is required.",
        "make_plots_en.py",
    )


if __name__ == "__main__":
    main()
