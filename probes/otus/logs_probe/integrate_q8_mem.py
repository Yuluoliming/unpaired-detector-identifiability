from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")

old_tail = """calibration before the calibration phase - then replicate on the bench with a different
random-init family before touching `scripts_joint/joint_trainer.py`.**"""
new_tail = """calibration before the calibration phase.**

**Q8 replication (`known_k_staged_calibration.py --mode replication`).** artifact-measured.
Pre-declared after Q7, before its own result; a replication of a post-hoc result, so it cannot
upgrade Q7's pre-declared failure. Two declared init families (f1_rng: fresh width-head +
encoder init from an independent RNG stream, initial width exactly the declared card-RMS;
f2_rng_perturbed: different stream, initial width = card-RMS x exp(0.05 eps_mu), a declared
+-5 % calibration perturbation; data/starting weights/schedule/subsets/eval seeds held fixed;
the paired `joint_control` reproduces Q7 bit-identically, max |delta| = 0.0). **Pre-declared read
SUPPORTED for both families:** reset_joint N=all 1.037 [1.033,1.042] (f1) and 1.034
[1.030,1.039] (f2), N=1000 1.035 [1.029,1.043] / 1.034 [1.029,1.038] - in band every seed at
both budgets; three families (nine init draws) agree to <=0.003 at N=all; within-event mass
ratio 0.931-0.948 vs 0.563-0.645 for the marginal-initialised joint arm; all 12 marginal
non-inferiority checks pass (mean mass W1 gauge delta -0.060, pair-pT delta -0.004, better
than control). Secondary: `reset_paired_only` is init-sensitive at N=1000 (1.088/1.101, out of
band) while `reset_joint` is stable at both budgets. Caveats: Delphes only; only a +-5 %
calibration perturbation probed; the recipe remains a PROPOSAL for the CMS arm (needs the
CMS-side paired sample and the conditional width/bias + correlation acceptance panel)."""
assert old_tail in t
t = t.replace(old_tail, new_tail)

old_ch = """reconstruction term, and re-init the amplitude at the declared calibration (bench-verified
to 1.035 in band on every seed), first replicated on the bench and then with a small
CMS-simulation calibration sample."""
new_ch = """reconstruction term, and re-init the amplitude at the declared calibration (bench-verified:
Q7 1.035, Q8 replicated at 1.034-1.037 in band on every seed across three init families,
marginals non-inferior); next is the CMS arm with a small CMS-simulation calibration sample."""
assert old_ch in t
t = t.replace(old_ch, new_ch)

old_open = """(a) Replicate the Q7 reset recipe on the bench with a different random-init
family (post-hoc recipe), then implement the paired-calibration arm in the joint trainer;"""
new_open = """(a) Implement the Q7+Q8 paired-calibration arm in `scripts_joint/joint_trainer.py`
(declared-weight D(z)=x term on a calibration subset + amplitude re-init at the declared
calibration before the calibration phase), then run it on CMS with ~10^3 CMS-simulation pairs;"""
assert old_open in t
t = t.replace(old_open, new_open)

p.write_text(t, encoding="utf-8")
print("memory Q8 integrated")
