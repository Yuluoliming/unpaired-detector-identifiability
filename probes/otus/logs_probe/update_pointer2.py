from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
old_start = t.index("> **Current pointer (2026-10-17, night):**")
old_end = t.index("\n\n", old_start)
old = t[old_start:old_end]
new = """> **Current pointer (2026-10-18):** see **§1.75 at the end of this file** for the A->B->C
> execution the user approved: the structured response channel (frozen physics-kernel shape +
> ONE calibrated scale) was implemented on the CMS joint model and probed on the known-K bench;
> a fresh Delphes surrogate paired-calibration sample was produced via WSL (4,843 matched train
> pairs) and the paired term validated end-to-end; a CMS-marginal distribution-level unfolding
> prototype and a validation protocol were delivered. Headline: with a frozen shape the width
> is held by a one-parameter anchor with NO pairs on the bench (0.997 every seed), but on CMS
> no trained arm beats simply freezing the declared calibration (marginal-only 1S/CMS 0.871,
> anchor 0.965, surrogate-paired 0.918, frozen reference 0.995-1.007). Session record:
> `docs/run_j_structscale_2026-10-18.md`. Tests: **835 OK, 2 skipped**. §1.74 remains the
> 2026-10-17/18 known-K information programme; §1.73 the 2026-10-17 cleanup."""
t = t[:old_start] + new + t[old_end:]
p.write_text(t, encoding="utf-8")
print("memory pointer updated")
