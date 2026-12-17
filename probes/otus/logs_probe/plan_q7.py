from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_plan_2026-10-17.md")
t = p.read_text(encoding="utf-8")
anchor = "## 4. File ownership and non-negotiable rules"
q7 = """### Q7 (added 2026-10-17 ~14:10 PT, after Q5's result and before its own result) `scripts_bench/known_k_staged_calibration.py` — teammate `forwardbudget`

Q5's conclusion - "the data and the decoder class are sufficient; the marginal term's drag is
the limitation" - is the hypothesis that decides the next CMS arm. Q7 tests it directly on the
same bench: start from the same converged marginal-only weights as Q5 and run the paired
lognormal-NLL phase with the marginal loss weight changed:
`staged_freeze` (marginal weight 0), `staged_reweight` (0.25 and 0.1), `staged_ramp`
(linear 1 -> 0 over the phase); N = 1000 and N = all, 3 seeds, same nested subsets.

Pre-declared read (fixed before running): do any staged arms put the pooled conditional-width
ratio inside [0.9, 1.1] on **every** seed at N = all, while the mass and pair-pT marginal W1
gauges stay within a declared tolerance of Q5's `marginal_plus_pairs(all)` (mass W1 gauge not
worse than +0.2 relative)? If yes, that recipe is the design of the next CMS joint-training
arm; if no, the model family, not the objective composition, is the limit and the report says
so. Evaluation uses Q5's conventions unchanged (per-muon z per (|eta|,pT) cell, s never
pooled; within-event decoded-mass ratio; marginal W1/KS with identity + floor + gauge).

## 4. File ownership and non-negotiable rules"""
assert anchor in t and "### Q7" not in t
t = t.replace(anchor, q7)
p.write_text(t, encoding="utf-8")
print("Q7 pre-declared in plan doc")
