from pathlib import Path

# 1) Tier-1 balance doc: append Round-2 / final section
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/tier1_balance_2026-10-19.md")
t = p.read_text(encoding="utf-8")
section = """

## 8. Round 2 (D2/D3 corrections) - final Tier-1 status

Round 2 corrected the two data-side references that blocked the joint validation.

### D2 - J/ψ prior composition

The J/ψ prior z mass distribution is **not a pure delta**: only **83.5 %** of it lies within
|m - 3.0969| < 10 MeV; the remaining 16.5 % is a broad component spread over the window
(continuum-like). Its variance (prior std 14.8 MeV) is subtracted by
`required_std = sqrt(var_x - var_z)`, which biases the target low. Using the **signal-core**
definition (prior filtered to the core; the same population the resolution excess is defined on):

* prior std 14.8 MeV -> **1.52 MeV** (core);
* required_std 23.81 -> **28.02 MeV (+17.7 %)**.

The model decoder is mass-blind, so calibrating the response on the signal core is legitimate; the
prior continuum component stays in training, and the full-prior definition remains the cross-check
(the 17.7 % difference is the D2 systematic band).

### D3 - J/ψ continuum background

Per-cell Gaussian+linear fits to the windowed data mass distributions give a mean background
fraction **f_bg = 0.252** (range 0.02-0.77; the high values are in low-count high-|eta| cells) and a
moment-level signal-width correction of **-2.7 %** (the flat background contributes little variance
inside the window). The correction does not change the conclusions but removes a few-per-cent bias.

### Corrected law and validation (window-matched)

Fitted to the 23 background-corrected J/ψ cells, in-loop through the forward model:

* offsets 0.0046 / 0.0056 / 0.0092 / 0.0127 / 0.0119 / 0.05 (last at its bound - high-|eta| offset
  is the least stable fitted number), global slope 2.7e-4 / GeV, knee 10.65 GeV;
* J/ψ cells: mean model/data **0.979**, rms **0.077**, trending **+0.85 %/GeV (3.6σ)** (declared
  law: 0.819, rms 0.268, +2.16 %/GeV 9.2σ);
* Z cells (independent, prior-limited): mean 1.190, rms 0.563, trend 0.74 %/GeV (1.5σ). The
  required_std(Z) prior band is 1951 / 2884 / 3521 MeV for +10 / nominal / -10 % prior natural
  width, so the Z ratio is inside the D2/D4 band;
* **independent Upsilon 1S check (no Upsilon information in the fit): 0.9595 x CMS** at the fitted
  law, and **1.0365** at the J/ψ-anchored amplitude. This is the first time the in-domain J/ψ data
  and the Upsilon 1S measurement are consistent with one response law.

### R3 - knee profile

Fixed-knee refits on the corrected J/ψ cells (residual scales are in units of the 8 % fit error):

| knee [GeV] | 8 | 10 | 12 | 15 | 18 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|
| fit rms | 0.633 | **0.618** | 0.620 | 0.650 | 0.708 | 0.757 | 0.863 | 0.913 |

Best knee **10 GeV**; within 1.10x of the best: **8-15 GeV**. The J/ψ pT coverage does not pin the
knee; R3 is validated as *bounded*, not as a precision number.

### Consolidated Tier-1 status

| reference | status | key evidence |
|---|---|---|
| R1 pT law | **validated** (J/ψ window-matched + independent Υ 1S) | declared 0.819 -> corrected 0.979 (rms 0.077, trend 0.85 %/GeV 3.6σ); Υ 1S 0.9595 at fitted law / 1.0365 at J/ψ-anchored amplitude; Z inside prior band |
| R2 \|eta\| shape | **validated as fitted shape** | per-eta offsets span 0.0046-0.05 (the high-|eta| end is bound-limited); residual pT trend flat |
| R3 knee | **validated as bounded** | profile band 8-15 GeV; best 10 GeV |
| R4 tail ratio | **validated as immaterial** | RMS sensitivity <1 % over r in [0,0.4]; line-shape distance flat; independent tail measurement data-limited |
| R5 sigma_cap | **validated as immaterial** | amplitude identical at cap 0.10/0.25/0.50 |
| R6 pt_max | **validated as immaterial** | <0.2 % amplitude between 100/200 GeV |
| R7 composition | **validated as documented conventions** | quadrature, eval tail multipliers 1.0/0.25, window selection, declared amplitude |

**Tier-1 is closed** in the sense that every reference now has a data validation statement with
its residual and band. Remaining caveats are Tier-2 (data-side) and are documented: D2 prior
composition (17.7 % target band), D3 background correction (2.7 %), Z prior natural-width band
(-32/+22 %), high-|eta| offset stability.

### Plan-A numbers superseded

The old plan-A calibration (s* = 0.7406, Upsilon 0.669) was built on the prior-contaminated
required width. With the corrected signal-core target:

* J/ψ-anchored amplitude **1.0891**;
* split-2 canonical ratios (selection-matched) J/ψ **0.9502**, Z **0.8641**;
* **Upsilon 1S = 1.0365** (the old 33 % deficit was an artefact of the prior-continuum variance in
  `required_std`).

Next: rebuild the plan-A config with the corrected law/amplitude and re-run A, then re-derive its
paper numbers (the A "OOS deficit" story must be replaced by the corrected result).
"""
if "Round 2 (D2/D3 corrections) - final Tier-1 status" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("tier1 doc updated")

# 2) ledger: append status closure
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/assumption_ledger_2026-10-19.md")
t = p.read_text(encoding="utf-8")
update = """

## 7. Update 2026-10-19 (Round 2): Tier-1 closed, with bands

Round 2 corrected the two data-side references that blocked the joint validation
(`docs/tier1_balance_2026-10-19.md` section 8):

* **D2 prior composition**: the J/ψ prior is only 83.5 % signal core within +-10 MeV; the broad
  component's variance was being subtracted by `required_std`, biasing it 23.81 -> 28.02 MeV
  (+17.7 %). The signal-core definition is now the calibrated target; the full-prior value is the
  D2 cross-check band.
* **D3 J/ψ background**: per-cell f_bg mean 0.252, moment correction -2.7 % of the target.
* **R1/R2 validated**: corrected law matches the 23 window-matched J/ψ cells (mean 0.979,
  rms 0.077, residual trend 0.85 %/GeV = 3.6 sigma) and independently predicts **Upsilon 1S =
  0.9595 x CMS** (1.0365 at the J/ψ-anchored amplitude). The Z cells are inside their prior-width
  band (required 1951-3521 MeV for +-10 % prior natural width).
* **R3 validated as bounded**: knee profile best 10 GeV, 1.10x band 8-15 GeV.
* **R4/R5/R6/R7** remain validated as before.
* **New plan-A numbers** (supersede s*=0.7406 / Upsilon 0.669): J/ψ-anchored amplitude 1.0891,
  split-2 J/ψ 0.9502 / Z 0.8641, Upsilon 1S 1.0365.
* Remaining Tier-2 bands: D2 prior composition (17.7 %), D3 background (2.7 %), Z prior natural
  width (-32/+22 %), high-|eta| offset at the fit bound.

Tier-1 (R1-R7) is closed with documented residuals and bands.
"""
if "Tier-1 closed, with bands" not in t:
    t = t.rstrip() + update
    p.write_text(t, encoding="utf-8")
    print("ledger updated")

# 3) memory section 1.85 + pointer
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 (Round 2) - D2/D3 corrections reconcile J/psi + Upsilon; Tier-1 closed (section 1.85)

**artifact-measured** on the retained CMS cached splits; no training. Artifacts:
`scripts_joint/tier1_corrected.py`, `scripts_joint/tier1_finalize.py`,
`outputs/cms_Joint/tier1_corrected/`, `outputs/cms_Joint/tier1_finalize/`,
`docs/tier1_balance_2026-10-19.md` section 8.

**D2 - prior composition.** The J/psi prior z mass distribution is only **83.5 % within
|m-3.0969|<10 MeV**; the remaining ~16.5 % broad component's variance is subtracted by
required_std = sqrt(var_x - var_z), biasing it low: prior std 14.8 -> 1.52 MeV (core), required
23.81 -> **28.02 MeV (+17.7 %)**. The signal-core definition (prior filtered to the core) is the
calibrated target; the full-prior number is the D2 band. (The model decoder is mass-blind, so
calibrating on the signal core is legitimate; prior continuum stays in training.)
**D3 - J/psi background.** Per-cell Gaussian+linear fits: mean f_bg 0.252 (0.02-0.77), moment-level
target correction -2.7 %.

**Corrected law** (fit to the 23 background-corrected J/psi window-matched cells, in-loop forward):
offsets 0.0046/0.0056/0.0092/0.0127/0.0119/0.05 (last at bound; high-|eta| least stable), global
slope 2.7e-4/GeV, knee 10.65 GeV. Validation:
- J/psi cells: mean **0.979**, rms **0.077**, trend +0.85 %/GeV (3.6 sigma) [declared law: 0.819,
  rms 0.268, +2.16 %/GeV 9.2 sigma];
- Z cells (independent, prior-limited): 1.190, rms 0.563, trend 0.74 %/GeV (1.5 sigma); Z
  required band 1951/2884/3521 MeV for +10/nominal/-10 % prior natural width;
- **independent Upsilon 1S (no Upsilon in the fit): 0.9595 x CMS** at the fitted law and
  **1.0365** at the J/psi-anchored amplitude -> the J/psi and Upsilon constraints are now
  consistent with one response law.
**R3 knee profile** (corrected cells): best 10 GeV; 1.10x band **8-15 GeV** -> valid as bounded,
not precision.
**R5/R6** unchanged: cap 0.10/0.25/0.50 and pt_max 100/200 immaterial (<0.2 % amplitude);
**R4** tail ratio immaterial (<1 % RMS); **R7** conventions documented.

**Tier-1 status: CLOSED** - R1/R2 validated (residuals + independent Upsilon), R3 bounded, R4-R7
validated; data-side D2/D3 corrected and D9 (mass-window selection) documented.

**Plan-A numbers superseded (important).** The old s*=0.7406 / Upsilon=0.669 came from the
prior-contaminated required width; with the corrected signal-core target the J/psi-anchored
amplitude is **1.0891**, split-2 canonical ratios **J/psi 0.9502 / Z 0.8641**, and **Upsilon 1S
= 1.0365** - the old 33 % "OOS deficit" was an artefact of the prior-continuum variance. Next:
rebuild the plan-A config from the corrected law/amplitude, re-run A, and replace the A
OOS-deficit narrative with the corrected result; carry the Tier-2 bands (D2 17.7 %, D3 2.7 %, Z
prior -32/+22 %, high-|eta| offset) in the paper systematic budget.
"""
if "section 1.85" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.85")
else:
    print("already present")
start = t.find("> **Current pointer (2026-10-19, Tier-1 pass):**")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, Tier-1 closed):** read **section 1.85 at the end of this "
        "file** and `docs/tier1_balance_2026-10-19.md` section 8. Tier-1 (R1-R7) is closed with "
        "bands: corrected law reproduces the window-matched J/psi cells (0.979, rms 0.077) and the "
        "independent Upsilon 1S (0.9595 at the fitted law, 1.0365 at the J/psi-anchored amplitude); "
        "Z inside its prior band; R3 knee bounded 8-15 GeV; R4-R7 validated. D2 prior composition "
        "(17.7 %) and D3 background (2.7 %) corrected. Plan-A numbers are superseded: J/psi-anchored "
        "amplitude 1.0891, split-2 0.9502/0.8641, Upsilon 1.0365 - rebuild the A config and re-run "
        "A next. Sections 1.84/1.83/1.82 remain required context."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
