from pathlib import Path

text = r'''# Minimal code set for reproducing the paper

Inventory for R0.4 of `docs/DIMUON_ANCHOR_RENAME_AND_RELEASE_FOR_DEEPSEEK_2026-11-05.md` (2026-11-06).

Scope: the smallest set of workspace files that can regenerate every figure, every table, and every derived number the paper quotes, excluding third-party libraries. Paths are relative to the project root. This file only records the inventory; it does not move or edit code.

## 1. State this inventory refers to

| item | value |
| --- | --- |
| project root | `C:\Users\AhrixMarin\Desktop\otus_rebirth` (current name; not a git repository) |
| paper source | `paper/main.tex`, 78,035 bytes, SHA-256 `F5319D389EE0D03BEC49B20B86C20D31A41FA2A2D61516069ACAF773129B1F34` |
| paper structure | 8 `\section{`, 5 `\begin{table`, 4 `\begin{figure`, 4 `\begin{equation`, 1 `\appendix`, 19 `\bibitem`, 1 `\end{document}` |
| number map | `docs/paper_numbers/number_map.yaml`, 501,187 bytes, SHA-256 `BD170D4AC395E48B5F9ECF091797F792363FAFBAF907AA01F9FFCEA9B1E5B65A` |
| checker | OK 1071, MISMATCH 0, UNSOURCED 0, STRUCTURAL 189, UNMAPPED 0, STALE_ANCHOR 0, SOURCE_ERROR 0 |

The 78,035-byte file is not the 76,997-byte Round 5 file recorded in `docs/ROUND5_FIX_STATUS_2026-11-05.md`. It contains later CSBS-revision edits (abstract wording, appendix formatting, added appendix text, `\onecolumngrid` layout). The checker was rerun on the current file and is green. R0 records this state and does not change it.

## 2. Paper object to entry point

| paper object | entry point | artifact consumed |
| --- | --- | --- |
| Fig. 1 mass response | `code/plots/fig_mass_response_v26.py` | `results/figures/paper/mass_response_three_regions.png`; `results/ml/fig_mass_response_v26.json` |
| Fig. 2 Fisher spectrum | `code/plots/fig_fisher_analytic.py` | `results/figures/paper/fisher_information.png`; `results/ml/fig_fisher_analytic.json` |
| Fig. 3 anchor scaling | `code/plots/fig_anchor_scaling_analytic.py` | `results/figures/paper/anchor_scaling.png`; `results/ml/fig_anchor_scaling_analytic.json` |
| Fig. 4 closure | `code/plots/fig_extrapolation.py` | `results/figures/paper/extrapolation_closure.png`; `results/ml/v26_meanlim/hist_validation.json`; `results/ml/closure_uncertainties.json` |
| Table I benchmark | `code/plots/make_benchmark_table.py` | `results/ml/baseline_benchmark.json`; `results/ml/same_estimator_rerun.json`; `results/ml/paired_bootstrap_table1.json` |
| Table II closure | `code/plots/make_closure_table.py` | `results/ml/v26_meanlim/hist_validation.json`; `results/ml/same_estimator_rerun.json` |
| Table III high-pT widths | `code/ml/matched_pt_jpsi_z.py`; `code/ml/matched_pt_summary.py` | `results/ml/matched_pt_jpsi_z.json` |
| Table IV cell sets | no single generator; membership in `code/tables/make_tables_round5.py` | `results/ml/same_estimator_rerun.json`; `results/ml/baseline_benchmark.json`; `results/ml/line_shape_gaussianity.json`; `results/ml/binning_sensitivity.json`; `results/ml/seed40_covariance_19cell.json` |
| Table V anchors | `code/tables/make_tables_round5.py` | `results/anchoring/summary.json`; `results/tables/anchors_jpsi_v1.csv` |
| abstract and Sec. III Fisher numbers | `code/ml/analytic_jacobian.py`; `code/ml/fisher_common_mode.py`; `code/ml/best_subsets.py` | `results/ml/analytic_jacobian.json`; `results/ml/fisher_common_mode.json`; `results/ml/best_subsets.json` |
| Sec. III floor and subsets | `code/ml/selection_recheck.py` | `results/ml/selection_recheck.json` |
| Sec. IV training residuals | `code/ml/train_residuals.py` | `results/ml/train_residuals_v26.json` |
| Sec. IV 40-seed scatter | `code/ml/seed40_covariance_19cell.py`; `code/ml/closure_highpt_seed40.py` | `results/ml/seed40_covariance_19cell.json`; `results/ml/closure_seed40_<seed>/hist_validation.json` |
| Sec. V pair-pT scaling | `code/ml/rebuild_preserved_quantities.py` | `results/ml/rebuild_preserved_quantities.json` |
| Sec. V truth-map toy | `code/ml/truth_map_properties.py` | `results/ml/truth_map_properties.json` |
| Sec. VI pair-covariance text | `code/ml/pair_matrix_cov.py` | `results/ml/pair_matrix_cov.json` |
| paper-number audit | `code/tools/check_paper_numbers.py` | `docs/paper_numbers/number_map.yaml`; `docs/paper_numbers/GENERATORS.yaml` |

## 3. Minimal code set (49 files)

### 3.1 Core physics (4)

| path | use | target |
| --- | --- | --- |
| `code/otus_core/__init__.py` | package API; re-exports the modules below | all figures; Methods |
| `code/otus_core/physics.py` | four-vector conventions, resonance masses, `rebuild_at_mass_4vec` | Methods; Fig. 1 truth; Table V mass offsets |
| `code/otus_core/detector.py` | five-parameter response family, tail and angular smearing | Methods; analytic family in Table I |
| `code/otus_core/metrics.py` | shared KS, chi2 and agreement metrics | Fig. 1 quality metrics; Methods |

### 3.2 Data and anchors (2)

| path | use | target |
| --- | --- | --- |
| `code/make_pairs.py` | NanoAOD to the 11-scalar dimuon pair shards | Sec. II dataset; Methods |
| `code/measure_anchor.py` | per-cell Voigt fit of the 20 conditional mass spectra | Table V; Sec. II anchors; produces `summary.json` and `anchor_mass_hists.npz` |

### 3.3 Response model and training (12)

| path | use | target |
| --- | --- | --- |
| `code/ml/__init__.py` | package marker | support |
| `code/ml/neural_response.py` | conditional density network and `soft_core_sigma` | Fig. 1; soft-core equation; Methods |
| `code/ml/fastsim.py` | sampler wrapper around the network | Fig. 1; closure; support |
| `code/ml/shape_objective.py` | width and peak loss terms | Sec. II training; Methods |
| `code/ml/fit_anchors_v2.py` | training loop, truth mixture, checkpoint writer | Fig. 1; Methods; `neural_response_v26_meanlim.pt` |
| `code/ml/validate_simulator.py` | per-bin simulated width and peak helpers | support for `validate_perbin` |
| `code/ml/validate_perbin.py` | Gaussian-plus-quadratic peak fit on a histogram | Table II; Fig. 1 |
| `code/ml/validate_hist.py` | full 36-slice closure and 526-value record | Table II; Fig. 4; Sec. IV |
| `code/ml/closure_uncertainties.py` | per-slice uncertainty budget (anchor, truth, tail) | Fig. 4 error bars; Sec. IV |
| `code/ml/rerun_same_estimator.py` | 2x2 soft/hist estimator matrix on the same events | Table II; 30/36 vs 21/36 |
| `code/ml/zprior.py` | Z prior width and window helpers | Sec. V; support |
| `code/ml/spectra_closure.py` | window loader shared by Jacobian scripts | support for `fisher_rank` and `analytic_jacobian` |

### 3.4 Benchmarks (4)

| path | use | target |
| --- | --- | --- |
| `code/ml/rochester_baseline.py` | five-parameter analytic family, fits and truth bins | Table I family rows |
| `code/ml/baseline_benchmark.py` | identity, constant, `a+b p_T`, family, lookup and network on 20 held-out cells | Table I |
| `code/ml/family_hist_benchmark.py` | family response evaluated with the histogram estimator | Table I family-hist row |
| `code/ml/paired_bootstrap_table1.py` | paired cell bootstrap and Table I point estimates | Table I intervals; Sec. IV |

### 3.5 Fisher, identifiability and subset selection (9)

| path | use | target |
| --- | --- | --- |
| `code/ml/fisher_rank.py` | reference Jacobian, cell truth, `THETA0` | Fig. 2; Fig. 3; Sec. III |
| `code/ml/analytic_jacobian.py` | analytic per-cell Jacobian and four-parameter marginals | Fig. 2; abstract; Sec. III |
| `code/ml/numeric_jacobian_fixed.py` | finite-difference Jacobian overlay (8 seeds) | Fig. 2 |
| `code/ml/fisher_common_mode.py` | fifth common-mode parameter, null direction, fixed-total-width bound | abstract; Sec. III |
| `code/ml/best_subsets.py` | oracle best 4/6/8 subsets and the 3876 count | Sec. III; Fig. 3 text |
| `code/ml/selection_recheck.py` | 19-cell floor and exhaustive subset curve | Fig. 3; abstract 1.13 and 50x |
| `code/ml/seed40_covariance.py` | 40-seed residual covariance base | Sec. IV 4.3% scatter |
| `code/ml/seed40_covariance_19cell.py` | 19-cell (16 low-pT + 3 high-pT) covariance | Sec. IV |
| `code/ml/closure_highpt_seed40.py` | per-seed closure for the three usable 40-200 GeV cells | input to the 19-cell covariance |

### 3.6 High-pT table (2)

| path | use | target |
| --- | --- | --- |
| `code/ml/matched_pt_jpsi_z.py` | reweighted Z versus J/psi widths in three abs(eta) bins | Table III; Sec. V |
| `code/ml/matched_pt_summary.py` | deconvolution and ratio summary | Table III; Sec. V |

### 3.7 Rebuild and truth checks (3)

| path | use | target |
| --- | --- | --- |
| `code/ml/train_residuals.py` | per-cell training residuals with the training sampler | Sec. IV 0.47% and 4.1% |
| `code/ml/rebuild_preserved_quantities.py` | y, phi and beta invariants plus pair-pT scaling | Sec. V 1.6% |
| `code/ml/truth_map_properties.py` | toy truth-map round-trip properties | Sec. V 0.3% |

### 3.8 Figure and table production (10)

| path | use | target |
| --- | --- | --- |
| `code/plots/style.py` | paper matplotlib style | all figures |
| `code/plots/refplots.py` | reference-plot helpers imported by `spectra_closure` | support |
| `code/plots/paper_plots.py` | data and simulation histogram plotting helpers | Fig. 1 |
| `code/plots/fig_mass_response_v26.py` | Fig. 1 | Fig. 1 |
| `code/plots/fig_fisher_analytic.py` | Fig. 2 | Fig. 2 |
| `code/plots/fig_anchor_scaling_analytic.py` | Fig. 3 | Fig. 3 |
| `code/plots/fig_extrapolation.py` | Fig. 4 | Fig. 4 |
| `code/plots/make_benchmark_table.py` | LaTeX for the baseline rows | Table I (partial; see Sec. 4) |
| `code/plots/make_closure_table.py` | LaTeX for the closure rows | Table II (partial; see Sec. 4) |
| `code/tables/make_tables_round5.py` | anchor and closure CSVs, table snippets, cell membership | Table IV; Table V |

### 3.9 Paper-number audit (2)

| path | use | target |
| --- | --- | --- |
| `code/tools/extract_paper_numbers.py` | extract every numeric token from `main.tex` | audit |
| `code/tools/check_paper_numbers.py` | recompute every registered quantity and compare | audit |

### 3.10 Text-level supporting script (1)

| path | use | target |
| --- | --- | --- |
| `code/ml/pair_matrix_cov.py` | event-level Jacobian and three-parameter pair-covariance fit (Pearson 0.97) | Sec. VI text |

## 4. Provenance gaps found while tracing

These are observations for later release steps. R0 does not modify them.

1. `docs/FIGURE_PROVENANCE.md` is stale for Figs. 2 and 3. It records `fig_fisher.py` and `fig_anchor_scaling.py` with old PNG hashes. The current PNGs were written at 2026-11-04 19:41 and 2026-11-05 00:26 by `fig_fisher_analytic.py` and `fig_anchor_scaling_analytic.py`. Current hashes:
   - `mass_response_three_regions.png` `EF5CC3966FDEC25032E2520742D8E0C76420A9A6FAB120E8ECEF3A06614A1BF7`,
   - `fisher_information.png` `1B3C68757C9B9238E847CCDFB01E3DC905DF72B6B0C0DC18915BA8F9E4BDCCE0`,
   - `anchor_scaling.png` `4CA33D770567C7BCAD054350A33F578FDEE4D841BA0100EA83F1141B0831B863`,
   - `extrapolation_closure.png` `346A62A40D0647069B3C100162F6213289672C33C82E0A2C5F8DB6573F870DA3`.
   The Fig. 4 provenance row also omits `closure_uncertainties.json`.
2. Table I is not generated by the recorded table script. `make_benchmark_table.py` reads only `baseline_benchmark.json` and emits six baseline rows. The current eight-row table also needs family-soft, family-hist, network-soft and network-hist rows from `same_estimator_rerun.json` and intervals from `paired_bootstrap_table1.json`. The table is inline in `main.tex`, not `\input`.
3. Table II is not generated by the recorded table script either. `make_closure_table.py` emits the hist/hist column only. The current table adds the soft/fit column and the 12/24 split from `same_estimator_rerun.json`. It is inline in `main.tex`, not `\input`.
4. Table V has drifted from its generator. `make_tables_round5.py` emits role `usable` and one-decimal errors; the current appendix uses role `Fisher only`, two-decimal errors, and dashes for the unusable cell. The current table was edited after generation. `results/tables/anchors_jpsi_v1.csv` is the machine-readable table, but its role column also predates the `Fisher only` relabel.
5. Tables III and IV have no generator. Their values are transcribed inline from `matched_pt_jpsi_z.json`, `same_estimator_rerun.json`, `baseline_benchmark.json`, `line_shape_gaussianity.json`, `binning_sensitivity.json` and `seed40_covariance_19cell.json`. A public release needs either generated tables or a checked-in cell-to-key mapping.

## 5. Fixed inputs a fresh machine needs

The code alone is not sufficient. These are the non-code inputs:

- `data/Run2012BC_DoubleMuParked_Muons.root` (CMS open data; not in a public archive in this checkout).
- `work/datasets/dimuon_pairs_v1/` (19 shards, 3.7 GB) and `work/datasets/dimuon_pairs_ss_v1/`.
- `work/hists/anchor_mass_hists.npz` and the sideband histograms under `work/hists/`.
- `work/zpriors/`.
- `results/ml/neural_response_v26_meanlim.pt`, SHA-256 `b70580667f2d5889140ecdac0a997d1b006aae574fad392d109d7d19424fd882`.
- `results/anchoring/summary.json`; `results/ml/v26_meanlim/hist_validation.json`; `results/ml/analytic_jacobian.json`; `results/ml/same_estimator_rerun.json`; `results/ml/baseline_benchmark.json`; `results/ml/paired_bootstrap_table1.json`; `results/ml/fig_*.json`.

## 6. Excluded as superseded or non-minimal

These exist in the workspace but are not in this set: `fig_mass_response.py`, `fig_fisher.py` and `fig_anchor_scaling.py` (superseded figure scripts); `fisher_normalized.py` and `anchor_scaling.py` (old npz-based spectra); `numeric_jacobian.py` (uncorrected per-cell angular draws); Z-position and synthetic-detector studies; QA and one-off diagnostic scripts under `code/`; and all of `tmp/`. A release builder should copy only the files listed in Sec. 3 plus the inputs in Sec. 5.
'''

p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/release/minimal_code_set.md")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(text, encoding="utf-8")
print(len(text))
