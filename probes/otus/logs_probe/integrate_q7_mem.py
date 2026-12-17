from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")

old_q5 = """**Read: the data and the decoder class are
sufficient; the marginal term's drag is the limitation - the next training should stage or
re-weight the objective, not collect more pairs.** Per-sample full-pairing ratio: jpsi
0.996, upsilon 1.020, z 0.694 (Z fails)."""
new_q5 = """**Read: the data and the decoder class are
sufficient.** Per-sample full-pairing ratio: jpsi 0.996, upsilon 1.020, z 0.694 (Z fails)."""
assert old_q5 in t
t = t.replace(old_q5, new_q5)

anchor = """**Q6 distribution-level unfolding (`known_k_unfolding.py`).**"""
q7 = """**Q7 staged/re-weighted objective (`known_k_staged_calibration.py`).** artifact-measured.
Pre-declared after Q5, before its own result. Starting from deterministically retrained Q5
marginal-only weights, five marginal-weight schedules (joint control w=1, freeze w=0,
reweight 0.25/0.1, linear ramp 1->0) at N=1000 and all, 3 seeds x 3 samples, identical
schedule, arm-independent RNG stream verified. **The pre-declared hypothesis (marginal drag)
is REFUTED and the pre-declared success rule FAILS:** the marginal weight is numerically
inert (max |delta pooled std(z)| over every arm/N/seed = 0.010); all staged arms stay at
pooled width 0.933-0.937 [seed min 0.885-0.886] at N=all, marginal gauges non-inferior, and
the within-event mass ratio is 0.563 for every arm. **Mechanism diagnosis (supplementary):
the limiter is the amplitude START POINT.** Re-initialising the width head at the declared
card-RMS calibration before the paired phase: `reset_paired_only` 1.079 [1.056,1.096] at
N=1000 and 1.042 [1.038,1.046] at N=all; **`reset_joint` (calibration init + the FULL joint
objective + paired NLL) 1.035 [1.031,1.039] / 1.035 [1.029,1.042] - in band on every seed at
both budgets, marginal gauges non-inferior (mass gauge delta -0.206/-0.061, pair-pT ~0,
within-event mass 0.935/0.945)**, while the same objective from the collapsed optimum at
lr 1e-3 fails (0.616), so the schedule is not the lever. **Recipe (proposal): keep the full
objective, add the paired reconstruction term, and re-init the amplitude at the declared
calibration before the calibration phase - then replicate on the bench with a different
random-init family before touching `scripts_joint/joint_trainer.py`.**

**Q6 distribution-level unfolding (`known_k_unfolding.py`).**"""
assert anchor in t and "Q7 staged" not in t
t = t.replace(anchor, q7)

old_ch = """(3) The forward width is fixable with paired information: ~1000 pairs are
sufficient for a supervised fit, but a marginal+paired objective drags it to 0.88-0.93 until
the composition is changed - the next joint-training arm should stage/re-weight the
marginal term, first on the bench and then with a small CMS-simulation calibration sample."""
new_ch = """(3) The forward width is fixable with paired information: ~1000 pairs are
sufficient; Q7 showed the marginal weight is inert and the binding factor is the amplitude
START POINT - the next joint-training arm should keep the full objective, add the paired
reconstruction term, and re-init the amplitude at the declared calibration (bench-verified
to 1.035 in band on every seed), first replicated on the bench and then with a small
CMS-simulation calibration sample."""
assert old_ch in t
t = t.replace(old_ch, new_ch)

old_open = """(a) A paired-calibration objective/staging arm on the bench (Q5 suggests it
is the deciding experiment for the forward width);"""
new_open = """(a) Replicate the Q7 reset recipe on the bench with a different random-init
family (post-hoc recipe), then implement the paired-calibration arm in the joint trainer;"""
assert old_open in t
t = t.replace(old_open, new_open)

p.write_text(t, encoding="utf-8")
print("memory Q7 integrated")
