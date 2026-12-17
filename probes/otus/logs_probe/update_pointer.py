from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
old = """> **Current pointer (2026-10-17):** see §1.73 at the end of this file for the cleanup
> session that touched the training/eval hot paths, the git index and the docs.
> Nothing is training. Tests: 778 OK, 2 skipped. Full summary:
> `docs/cleanup_2026-10-17.md`."""
new = """> **Current pointer (2026-10-17, night):** see **§1.74 at the end of this file** for the
> known-K information programme run overnight: the per-event inverse was measured to be at
> its identity ceiling, the unpaired marginal objective was measured to be numerically blind
> to the true response, the diagnostic families were shown unable to certify the conditional
> response, and the forward width was shown fixable by ~1000 paired events only after the
> objective composition is changed. Full results: `docs/known_k_information_2026-10-17.md`;
> pre-declared protocol: `docs/known_k_information_plan_2026-10-17.md`; code:
> `scripts_bench/`. Tests: 787 OK, 2 skipped. §1.73 remains the 2026-10-17 cleanup session
> (`docs/cleanup_2026-10-17.md`)."""
if old in t:
    t = t.replace(old, new)
    p.write_text(t, encoding="utf-8")
    print("pointer updated")
else:
    print("POINTER NOT FOUND")
