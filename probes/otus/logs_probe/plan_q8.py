from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_plan_2026-10-17.md")
t = p.read_text(encoding="utf-8")
anchor = "## 4. File ownership and non-negotiable rules"
q8 = """### Q8 (added 2026-10-17 ~15:00 PT, before its own result) `known_k_staged_calibration.py --mode replication` — teammate `forwardbudget`

Q7's `reset_joint` recipe (declared-calibration amplitude init + the FULL joint objective + the
paired NLL, in band on every seed) was found after its pre-declared arms failed, so it is
post-hoc. Q8 replicates it on at least two further random-init families: `f1_rng` (fresh
width-head/encoder init from an independent RNG stream, initial width exactly the declared
card-RMS) and `f2_rng_perturbed` (different stream, initial width = card-RMS x exp(0.05 eps_mu),
a declared ±5 % perturbation around the same calibration); data, marginal-only starting weights,
schedule, nested subsets and evaluation seeds held fixed; paired `joint_control` from the same
weights.

Pre-declared read: for BOTH new families, `reset_joint` pooled conditional width ratio in
[0.9, 1.1] on every seed at N=all (N=1000 secondary) with marginal gauges <= joint_control +
0.20 per sample/observable. A replication can only support or weaken the recipe; it cannot
upgrade Q7's pre-declared failure.

## 4. File ownership and non-negotiable rules"""
assert anchor in t and "### Q8" not in t
t = t.replace(anchor, q8)
p.write_text(t, encoding="utf-8")
print("Q8 pre-declared in plan doc")
