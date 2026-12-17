# Unpaired Detector-Response Identifiability on CMS Dimuons

Analysis code, simulation/validation drivers, configurations, and test suites for the study **"What unpaired dimuon data determine in a detector-response model"** (UC Irvine Physics H196 senior thesis by Ziqing Li, advised by Prof. Daniel Whiteson, in collaboration with Jessica N. Howard and Virat Varada).

## Overview

Unpaired fast-simulation methods (such as OTUS) train detector-response models directly from unlabeled truth and reconstructed samples without event-by-event pairing. This repository provides the code used to diagnose unpaired failure modes, quantify the dimuon identifiability boundary, and build a regularized calibration model across three stages:

1. **Diagnosis (Delphes & closed-world $Z \to \mu^+\mu^-$):**
   - Evaluates unpaired neural generators (five free architectures + one structured per-muon generator) against paired controls using sample-only checks, single-muon observables, and a held-out 14-feature classifier two-sample test (`IDN-C2ST` and independent clean-room `REV1`).
2. **Boundary (Fisher-information analysis):**
   - Separates dimuon-mass-determined modes (momentum scales, resolution stretches, barrel–endcap offset difference $d_0 - d_1$) from the global charge-odd curvature offset $\bar{d}$.
3. **Construction & CMS Run 2012B+C Calibration:**
   - Pairs a full-simulation empirical quantile kernel ($14.0 \times 10^6$ matched CMS `DYJetsToLL` muons) with regularized $48 \times 96$ fine-grid correction fields ($E, O$) and 48-bin profiles ($K, L$), validated in 200-replica closed-world suites (`FGV1`) and applied to CMS Run 2012B+C open data (`FGDATA1`, independently reproduced by `FGDATA1-REV1`) with held-out closure tests on $\psi(2S)$ and $\Upsilon(1S)$.

## Repository Layout

| Path | Contents |
|---|---|
| `src/otus_analysis/` | Core analysis library: paired kernel engine, background & joint-fit layers, fine-grid field solver, path registry, and task verification utilities |
| `src/otus_fastsim/` | Paired full-simulation fast-simulator package |
| `studies/FGV1/` | Frozen 200-replica closed-world validation driver (`fgv1.py`) and Colab A100 runner |
| `studies/FGDATA1/` | Formal CMS Run 2012B+C data-stage and held-out G4 drivers (`fgdata1_qdata.py`, `fgdata1_solve.py`, `fgdata1_g4.py`) |
| `studies/FGDATA1-REV1/` | Independent clean-room second implementation of the data stage |
| `scripts/`, `configs/` | Experiment runners and YAML/TOML configurations across all project stages |
| `tests/` | Unit and regression tests for `otus_analysis` and `otus_fastsim` |
| `probes/` | Diagnostic and exploratory probe scripts |

## Data & Scope of This Snapshot

This repository is a code-only snapshot. Manuscript drafts, large CMS Open Data ROOT files, generated PYTHIA pools, binary caches, intermediate JSON/CSV artifacts, and internal working notes are intentionally excluded.

The analysis uses public $\sqrt{s} = 8\text{ TeV}$ datasets from the [CERN Open Data Portal](https://opendata.cern.ch/):
- CMS Run 2012B/C `DoubleMuParked` (records `12365`, `12366`)
- CMS Run 2012B/C `TauPlusX` (records `12358`, `12359`)
- CMS Simulated `DYJetsToLL` (record `12353`)

Local data roots are resolved via `src/otus_analysis/paths.py`.

## Environment & Tests

- **Python:** 3.10+ with PyTorch (CUDA recommended for full-scale solves), NumPy, SciPy, scikit-learn, Matplotlib, and pytest.
- **Run core test suite:**
  ```bash
  python -m pytest tests/
  ```

## Acknowledgments & Generative AI Use

We thank Daniel Whiteson, Jessica N. Howard, and Virat Varada for discussions and collaboration, and acknowledge the CMS Collaboration and CERN Open Data Portal for the Run 2012B+C datasets.

Generative AI tools were used extensively in this work. AI assistants (Anthropic Claude models and Google Antigravity) drafted task specifications and analysis and plotting code, executed formal runs from frozen written specifications, and checked arithmetic. The research questions and recorded decisions are the author's.
