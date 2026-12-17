from pathlib import Path

# 1) corrigendum addendum to the pT-law validation note
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/kernel_pt_law_validation_2026-10-19.md")
t = p.read_text(encoding="utf-8")
addendum = """

## 8. Addendum (2026-10-19, later): selection matching, and a corrected magnitude

The first version of the cell test compared the model's **unselected** decoded distribution with
the **mass-window-selected** data distribution. The CMS data are selected (J/psi:
3.0369-3.1569 GeV; Z: 70-110 GeV), so the decoded events must be selected by the same window
before the comparison. Applying the window to the decoded events changes the numbers materially:
the J/psi model/data ratio in the high-pT cells falls from 1.67-2.01 to **0.94-1.12** (see
`docs/tier1_balance_2026-10-19.md` for the corrected tables).

The **corrected, window-matched statement** is:

* declared law, J/psi cells: mean model/data **0.785**, range 0.60-1.15, pT trend
  **+2.17 %/GeV (9.2 sigma)**, chi2/dof 18.4 - the declared pT dependence is still inconsistent
  with the data, but the discrepancy is smaller and is dominated by the low-pT side, not by an
  exaggerated high-pT tail;
* declared law, Z cells (wide window, so almost unchanged): mean 1.309, trend +6.23 %/GeV
  (12.4 sigma);
* the "falsified" wording stands **only in the window-matched form**; the un-windowed magnitudes
  quoted in sections 3-5 above are superseded by this addendum.

The corrected law (fitted to the window-matched J/psi cells) flattens the J/psi cells to
0.996 +/- 0.018 (trend 0.8 sigma) but then under-predicts the Z cells and over-predicts the
Upsilon 1S width; the residual inconsistency is carried by the data-side references (J/psi
continuum background, Z prior/natural width), i.e. by Tier-2 items. The single-law question is
therefore **open** and is being resolved in the Tier-1 balance pass.
"""
if "selection matching, and a corrected magnitude" not in t:
    t = t.rstrip() + addendum
    p.write_text(t, encoding="utf-8")
    print("kernel doc addendum added")

# 2) ledger update section
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/assumption_ledger_2026-10-19.md")
t = p.read_text(encoding="utf-8")
update = """

## 6. Update 2026-10-19 (Tier-1 balance pass)

Results: `docs/tier1_balance_2026-10-19.md`. Status changes:

* **New reference D9 - mass-window selection.** The data x samples are mass-window selected and
  the comparison population must be selection-matched. This was missing from the response tests
  and changes the pT-law numbers materially (J/psi high-pT model/data 1.67-2.01 -> 0.94-1.12).
  It now belongs to the response definition (R7) and to the canonical estimator's ensemble.
* **R1 pT law**: re-derived window-matched; declared law still inconsistent (J/psi mean 0.785,
  range 0.60-1.15, trend +2.17 %/GeV 9.2 sigma; Z +6.23 %/GeV 12.4 sigma). A corrected law
  (global slope, knee 15.8 GeV) flattens J/psi (0.996 +/- 0.018, 0.8 sigma) but fails Z and
  over-predicts Upsilon 1.53x -> **no single 1-D law satisfies J/psi + Z + Upsilon; the residual
  is carried by Tier-2 data-side references**.
* **R2 |eta| shape**: fitted jointly; the data require ~3x the declared |eta| spread. Validated
  within the J/psi window-matched range, not for Z (Tier-2 limited).
* **R3 knee**: fitted 15.8 GeV (weakly constrained; J/psi cells do not pin it). Reported, not yet
  adopted for the plan-A amplitude.
* **R4 tail ratio**: validated as immaterial - line-shape distance flat in r, delivered-RMS
  sensitivity <1 % over r in [0,0.4]; the data/model far-tail difference is D2/D4-limited.
* **R5 sigma_cap, R6 pt_max**: validated as immaterial (<0.2 % amplitude, <1.5 % Upsilon).
* **R7 composition**: documented (two-step quadrature, eval tail multiplier 0.25, selection
  matching); validated as conventions.
* **Blocking for a Tier-1 "all validated" statement**: D2 (Z prior/natural width), D3 (J/psi
  continuum background inside the window), D4 (Z DY background). They must be corrected before
  the law can be refitted and validated jointly; then the plan-A s*/Upsilon are recomputed.
"""
if "Tier-1 balance pass" not in t:
    t = t.rstrip() + update
    p.write_text(t, encoding="utf-8")
    print("ledger update added")

# 3) memory section 1.84 + pointer
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
section = """

### 2026-10-19 (Tier-1 pass) - selected-sample matching, corrected law, and the three-way inconsistency (section 1.84)

**artifact-measured** on the retained CMS cached splits + plan-A declared kernel; no training.
Artifacts: `scripts_joint/tier1_law_fit.py`, `scripts_joint/tier1_tail_test.py`,
`outputs/cms_Joint/tier1_balance/`, `outputs/cms_Joint/tier1_tail_test/`,
`docs/tier1_balance_2026-10-19.md`.

**Key discovery 1 - mass-window selection.** The data x samples are mass-window selected (J/psi
3.0369-3.1569 GeV; Z 70-110 GeV). The earlier pT-law test compared the model's UNSELECTED decoded
distribution to the SELECTED data. Applying the same window to decoded events drops the J/psi
high-pT model/data ratio from 1.67-2.01 to 0.94-1.12. Window-matched declared-law status: J/psi
cells mean 0.785, range 0.60-1.15, trend +2.17 %/GeV (9.2 sigma), chi2/dof 18.4; Z cells mean
1.309, trend +6.23 %/GeV (12.4 sigma). The "falsified" claim of section 1.82 stands only in this
window-matched form; its un-windowed magnitude is superseded (corrigendum added to
`docs/kernel_pt_law_validation_2026-10-19.md`).

**Key discovery 2 - no single 1-D law fits the data-side constraints.** A law fitted to the 23
window-matched J/psi cells (in-loop through the exact forward model; selected family: per-eta
offset + global slope + free knee; fitted knee 15.8 GeV, slope 1.8e-4/GeV, offsets 0.0066-0.0242)
flattens the J/psi cells (mean 0.996, rms 0.018, trend 0.19 %/GeV, 0.8 sigma) but then:
- under-predicts the Z cells (mean 0.852, range 0.44-1.41, trend +1.57 %/GeV, 3.1 sigma);
- with split-1 selection-matched amplitude recalibration (scale 1.3374; unwindowed comparison
  1.1861) gives split-2 canonical ratios J/psi 1.256 / Z 0.739 and **Upsilon 1S 1.528 x CMS**
  (old law: 0.669).
The residual inconsistency is carried by the DATA-SIDE references, not the response: J/psi
continuum background inside the window (D3), Z prior/natural-width (D2) and DY background (D4).

**R4 tail ratio**: line-shape distance essentially flat in r (0.1638 at r=0 to 0.1672 at r=0.4);
declared r=0.25 consistent; delivered-RMS sensitivity <1 % over r in [0,0.4]; data/model far-tail
difference (outside 3 robust widths: data 0.079 vs model 0.045) is D2/D4-limited, not the tail
ratio -> R4 validated as immaterial, not independently measurable with these samples.
**R5/R6**: sigma_cap 0.10/0.25/0.50 and pt_max 100/200 are immaterial (amplitude identical to
<0.2 %, Upsilon unchanged; tail sensitivity <1.5 %).
**R7**: composition conventions documented and now explicit: two flow steps in quadrature; eval
core/tail multipliers 1.0/0.25; **mass-window selection applied to decoded events** (new, part of
the response definition); amplitude declared, not trainable.

**Status.** R4/R5/R6/R7 validated/bounded. R1/R2/R3 are done as far as the data allow: the law is
corrected and validated within the J/psi window-matched range, but Tier-1 cannot be declared "all
validated" because a single law does not satisfy J/psi cells + Z cells + Upsilon simultaneously;
that inconsistency localizes to Tier-2 data-side references (D2/D3/D4). The goal therefore stays
open: next round (1) per-cell J/psi background subtraction from sidebands (D3), (2) Z prior/
natural-width and DY checks (D2/D4), (3) selection-consistent canonical definition and s*
recomputation, (4) joint law fit with Upsilon 1S as an independent constraint, (5) only then update
the plan-A numbers (current s*=0.7406 / Upsilon 0.669 are superseded pending this).
"""
if "section 1.84" not in t:
    t = t.rstrip() + section
    p.write_text(t, encoding="utf-8")
    print("appended 1.84")
else:
    print("already present")
start = t.find("> **Current pointer (2026-10-19, final):**")
if start != -1:
    end = t.find("\n\n", start)
    new_pointer = (
        "> **Current pointer (2026-10-19, Tier-1 pass):** read **section 1.84 at the end of this "
        "file** and `docs/tier1_balance_2026-10-19.md`. Two discoveries: (1) mass-window selection "
        "must be applied to decoded events (the earlier pT-law 'falsification' magnitude is "
        "corrected; window-matched J/psi mean 0.785, trend +2.17 %/GeV 9.2 sigma); (2) no single "
        "1-D law satisfies J/psi cells + Z cells + Upsilon 1S - corrected law flattens J/psi "
        "(0.996+/-0.018) but gives Z 0.852, Upsilon 1.528. R4/R5/R6/R7 validated/bounded; "
        "R1/R2/R3 done but Tier-1 not closed: next round must correct the Tier-2 data-side "
        "references (D3 J/psi background, D2/D4 Z prior/background) and re-derive s*/Upsilon. "
        "Sections 1.83 (ledger), 1.82/1.81/1.80 remain required context."
    )
    t = t[:start] + new_pointer + t[end:]
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
