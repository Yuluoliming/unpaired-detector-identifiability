from pathlib import Path

text = '''# RELEASE STATUS - dimuon_anchor rename and public-repository preparation

Task book: docs/DIMUON_ANCHOR_RENAME_AND_RELEASE_FOR_DEEPSEEK_2026-11-05.md
Status date: 2026-11-05 (local, America/Los_Angeles). Executed R0-R2; R3 is the manual stop.
Working root: C:\\Users\\AhrixMarin\\Desktop\\otus_rebirth (not yet renamed).

## R0 - inventory (done)

### R0.1 Git

Not a git repository. git rev-parse --is-inside-work-tree exits 128 with:

    fatal: not a git repository (or any of the parent directories): .git

No git status and no commits exist. This is expected to change at R5.

### R0.2 Disk and top-level sizes

Filesystem total 759,220,613,120 bytes; used 528,879,521,792; free 230,341,091,328 (about 214.5 GiB).

| top-level item | bytes | files |
| --- | ---: | ---: |
| work | 6,597,979,179 | 730 |
| data | 4,062,253,182 | 4 |
| reading | 349,434,282 | 87 |
| tmp | 187,531,300 | 6,084 |
| results | 34,517,372 | 867 |
| deliverables | 22,761,339 | 26 |
| docs | 19,055,506 | 242 |
| paper | 4,577,095 | 34 |
| .dsh-project-memory | 7,830,933 | 596 |
| .dsh-meow | 4,629,133 | 10 |
| code | 2,544,580 | 296 |
| reviews | 58,121 | 2 |
| .mem | 466 | 1 |

Root files include MANIFEST.json (76,285), MANIFEST.sha256 (37,744), reproduce.sh (7,625), requirements.txt (185).

### R0.3 Closure reproduction

Script: code/ml/validate_hist.py
Command:

    py -3.10 code/ml/validate_hist.py --ckpt results/ml/neural_response_v26_meanlim.pt --n-resample 120000 --kin-cap 16000000 --out results/ml/r0_closure_repro_20261105

Exit 0, wall time 67.6 s. Output: results/ml/r0_closure_repro_20261105/hist_validation.json
Comparison:

    py -3.10 code/ml/compare_closure_repro.py results/ml/v26_meanlim/hist_validation.json results/ml/r0_closure_repro_20261105/hist_validation.json results/ml/r0_closure_reproducibility.json

Result: archived numeric leaves 526; rerun leaves 527; common paths 526; identical 526; differing 0; only-archived 0; only-rerun 1 (common_rho = 0.0). Checkpoint SHA-256 b70580667f2d5889140ecdac0a997d1b006aae574fad392d109d7d19424fd882. n_resample 120000, simulator_seed 31415, rng_seed 2024. Overall primary 21/36 in both.

This is the 526/526 record quoted in the paper. The single extra rerun leaf is a field absent from the archived JSON, not a changed value.

### R0.4 Minimal code set

File: docs/release/minimal_code_set.md, 13,943 bytes, SHA-256 2D509E604E7CC499F298A66C432C4C5A586BC2AEEA29E7022FE5509154536B22.

It lists 49 files in ten groups: core physics 4; data and anchors 2; response model and training 12; benchmarks 4; Fisher/identifiability/subset 9; high-pT table 2; rebuild and truth 3; figures and tables 10; paper-number audit 2; text-level pair covariance 1. Every entry names the paper figure, table or section it serves.

The document also records five provenance gaps that must be fixed before the public export:

1. docs/FIGURE_PROVENANCE.md still names fig_fisher.py and fig_anchor_scaling.py and old PNG hashes for Figs. 2 and 3. Current producers are fig_fisher_analytic.py and fig_anchor_scaling_analytic.py. The Fig. 4 row omits closure_uncertainties.json.
2. Table I is inline and is not produced by make_benchmark_table.py, which emits six baseline rows only and does not include the family/network soft/hist rows or the paired-bootstrap intervals.
3. Table II is inline and is not produced by make_closure_table.py, which emits hist/hist only and does not include the soft/fit column or the 12/24 split.
4. Table V has drifted from make_tables_round5.py: the generator emits role "usable" and one-decimal errors, while the current appendix uses role "Fisher only", two-decimal errors and dashes for the unusable cell.
5. Tables III and IV have no generator; their values are transcribed from JSON.

### R0.5 Environment

File: docs/release/env_snapshot.txt, generated 2026-11-06 UTC.
Python 3.10.0, Windows 10.0.19045, 32 CPUs. Installed: numpy 1.23.5, scipy 1.15.3, torch 2.11.0+cu126, uproot 5.7.6, awkward 2.13.0, matplotlib 3.10.9, PyYAML 6.0.3, PyMuPDF 1.28.2, h5py 3.16.0, nbformat 5.11.1, jupyter-client 8.10.0, zstandard 0.25.0.
Missing: pandas, onnx, onnxruntime, pytest, nbconvert, notebook, numba, boost-histogram, particle, hepstats, vector.
GPU: NVIDIA GeForce RTX 4080 Laptop GPU, CUDA 12.6.

### R0 status

No BLOCKED item. R0 does not modify the paper, the data, or any result.

## R1 - hardcoded paths (done)

Scope: code/, tools/, tmp/, paper/. Patterns: otus_rebirth, AhrixMarin, C:\\\\, C:/, /home/, /sessions/, Desktop. Text file types only. tools/ does not exist, so it contributes zero hits.

File: docs/release/hardcoded_paths.csv, 1,328,707 bytes, SHA-256 6C656EA69286471EF45369BE9F54F1F0D41F36BEABCB077A26370B7692311A2B.
Rows: 7,305 over 327 files. One line with several pattern matches yields several rows, because each occurrence is recorded separately.

| area | category | rows | meaning |
| --- | --- | ---: | --- |
| code/ | a | 7 | runtime absolute paths, 2 unique lines (3 and 4 pattern rows each) |
| code/ | b | 8 | comments/docstrings, 6 unique lines |
| paper/ | c | 151 | paper/main.log build log |
| tmp/ | a | 346 | scratch scripts that use absolute paths at runtime |
| tmp/ | b | 222 | scratch comments/docs |
| tmp/ | c | 6,571 | scratch JSON, logs and text records |

The code/ (a) lines are:

- code/qa_peaks.py:15 - DATA = absolute path to data/Run2012BC_DoubleMuParked_Muons.root
- code/ml/otus_comparison.py:12 - OTUS = absolute path to the sibling otus checkout

The code/ (b) lines are:

- code/identify/ambiguity.py:31
- code/identify/q_bias_symmetry.py:20
- code/plots/paper_plots.py:3
- code/plots/refplots.py:5
- code/plots/style.py:3
- code/response/__init__.py:1

The CSV is the pre-R2 snapshot. Its r2_action column marks the two code/ (a) lines as refactor and everything else as none/preserve. A post-R2 scan of code/ gives category (a) = 0 and category (b) = 8 pattern rows.

Scope decision recorded here: the 346 tmp/ (a) occurrences are scratch scripts, not part of the exported repository. They are left unchanged, consistent with R-a (nothing deleted or rewritten in the working tree) and with R5 (the public repository is an export of the minimal set). They are listed in the CSV so the decision is auditable.

### R1 status

No BLOCKED item. The only deviation is that R2 refactors release code, not the tmp scratch copies; reason above.

## R2 - code independent of location (done, with scope note)

### New module

File: code/otus_core/paths.py, 1,145 bytes, SHA-256 629ED7F9ED3BEEAC3E311B499551D3F4250647F294C3EA5CE241FDA07A2469A1.

API:

- ROOT = Path(__file__).resolve().parents[2]
- DATA = DIMUON_ANCHOR_DATA if set, else ROOT / "work"
- NANOAOD = DIMUON_ANCHOR_NANOAOD if set, else ROOT / "data" / "Run2012BC_DoubleMuParked_Muons.root"
- require_nanoaod() returns NANOAOD or raises FileNotFoundError with the variable name and the expected file name.

### Files changed

| file | change | backup |
| --- | --- | --- |
| code/qa_peaks.py | imports NANOAOD from otus_core.paths; ap.error if the file is absent; opens NANOAOD | code/qa_peaks.py.bak_release |
| code/make_pairs.py | imports NANOAOD and ROOT; SystemExit with instructions if absent; manifest source is now relative when inside ROOT, otherwise the basename | code/make_pairs.py.bak_release |
| code/ml/otus_comparison.py | OTUS = DIMUON_ANCHOR_OTUS if set, else ROOT.parent / "otus"; docstring says so | code/ml/otus_comparison.py.bak_release |

No other file was modified. Sizes and hashes after R2:

- code/qa_peaks.py 4,451 bytes, SHA-256 314C461913A69DCDAA9AA89024E1B57F58F24F99A17187F8EFCB20C5015269D8
- code/make_pairs.py 7,773 bytes, SHA-256 A511D1929F40C8DEF84135A2017F7E24FFB86D79755DD6DDCE2A9C4D35A8CCCE
- code/ml/otus_comparison.py 4,742 bytes, SHA-256 E91AACBF35B66CD0C62A4C3F53CB4911835F6834AEE0154E3D327CDEEC1F38E8

### Verification

1. py_compile on paths.py, qa_peaks.py, make_pairs.py and otus_comparison.py: exit 0.
2. py -3.10 code/qa_peaks.py --help: exit 0, usage printed.
3. py -3.10 code/make_pairs.py --help: exit 0, usage printed.
4. Import test from code/: ROOT, DATA and NANOAOD resolve as expected; require_nanoaod() returns the file. Setting DIMUON_ANCHOR_DATA=D:\\tmp\\data and DIMUON_ANCHOR_NANOAOD=D:\\tmp\\raw.root changes DATA and NANOAOD to those paths.
5. py -3.10 code/tools/check_paper_numbers.py: OK 1071, MISMATCH 0, UNSOURCED 0, STRUCTURAL 189, UNMAPPED 0, STALE_ANCHOR 0, SOURCE_ERROR 0.
6. Closure rerun after R2:

    py -3.10 code/ml/validate_hist.py --ckpt results/ml/neural_response_v26_meanlim.pt --n-resample 120000 --kin-cap 16000000 --out results/ml/r2_closure_repro_20261105
    py -3.10 code/ml/compare_closure_repro.py results/ml/v26_meanlim/hist_validation.json results/ml/r2_closure_repro_20261105/hist_validation.json results/ml/r2_closure_reproducibility.json

Result: 526/526 common numeric leaves identical, differing 0; overall 21/36 in both; the only extra rerun leaf is common_rho = 0.0. Checkpoint SHA-256 unchanged.

R2 status: done for release code. No BLOCKED item. Scope exception: 346 tmp/ (a) lines are not refactored because tmp/ is neither imported nor exported.

## R3 - manual rename (STOP HERE)

DeepSeek stops at this point. The human should do the following, in order:

1. Close every program that has this folder open: DeepSeek, VS Code, terminals, Explorer windows, and any running LaTeX compile.
2. In Explorer, rename

       C:\\Users\\AhrixMarin\\Desktop\\otus_rebirth

   to

       C:\\Users\\AhrixMarin\\Desktop\\otus_program\\legacy\\dimuon_anchor

3. Reconnect the new folder to the Claude desktop session; the old path will stop working. Optionally rename the claude.ai Project from "OTUS_rebirth".
4. If the DeepSeek project memory is indexed by path, reopen the new path using DeepSeek's own mechanism.
5. Tell DeepSeek "已改名". Execution resumes at R4.

Do not run R4-R14 before the rename. R4 will redo both validations and compile the paper twice; R5 creates release/dimuon_anchor/ from the renamed tree.

## Files created by R0-R2

- docs/release/minimal_code_set.md
- docs/release/hardcoded_paths.csv
- docs/release/env_snapshot.txt
- docs/RELEASE_STATUS_2026-11-05.md (this file)
- code/otus_core/paths.py
- code/qa_peaks.py.bak_release
- code/make_pairs.py.bak_release
- code/ml/otus_comparison.py.bak_release
- results/ml/r0_closure_repro_20261105/hist_validation.json
- results/ml/r0_closure_reproducibility.json
- results/ml/r2_closure_repro_20261105/hist_validation.json
- results/ml/r2_closure_reproducibility.json
'''

p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/RELEASE_STATUS_2026-11-05.md")
p.write_text(text, encoding="utf-8")
print(len(text))
