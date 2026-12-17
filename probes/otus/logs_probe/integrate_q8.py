from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")

# 1) append Q8 to section 6.6 (after the "needs a different-seed replication" sentence)
anchor = """It needs a
different-seed replication on the bench, and then the CMS arm with the conditional
panel + correlation test as acceptance, before implementation in
`scripts_joint/joint_trainer.py`."""
q8 = """It needed a replication with a different random-init family; **Q8 supplied that and the
recipe held.**

**6.7 Q8 — the recipe replicates across random-init families.** Source:
`scripts_bench/known_k_staged_calibration.py --mode replication` ->
`outputs/cms_Joint/bench_information/staged_replication/{results.json,RESULTS.md}`;
pre-declared after Q7 and before its own result; a *replication of a post-hoc result*, so it
cannot upgrade Q7's pre-declared failure — it can only support or weaken the recipe. Two
declared families: `f1_rng` (fresh width-head + encoder init from an independent RNG stream,
initial width exactly the declared card-RMS) and `f2_rng_perturbed` (different stream, initial
width = card-RMS x exp(0.05 eps_mu), a declared ±5 % calibration perturbation); data, starting
weights (signature-verified), schedule, subsets and evaluation seeds held fixed; the paired
`joint_control` reproduces Q7's bit-identically (max |Δ| = 0.0).

| family | `reset_joint` N=1000 [seed range] | `reset_joint` N=all [seed range] | verdict |
|---|---|---|---|
| Q7 (original) | 1.035 [1.031, 1.039] | 1.035 [1.029, 1.042] | in band every seed |
| f1_rng | 1.035 [1.029, 1.043] | 1.037 [1.033, 1.042] | in band every seed |
| f2_rng_perturbed (±5 % calibration) | 1.034 [1.029, 1.038] | 1.034 [1.030, 1.039] | in band every seed |

**Q8's pre-declared read: SUPPORTED for both new families.** The recipe is not a single-draw
coincidence: three init families (nine init draws) agree to ≤0.003 in the pooled width at
N=all; the within-event mass ratio becomes 0.931-0.948 (vs 0.563-0.645 for the marginal-
initialised joint arm), i.e. the calibration init also fixes the operational resolution; and
all 12 marginal non-inferiority checks against the paired control pass (mass W1 gauge Δ mean
-0.060, pair-pT Δ -0.004, i.e. better than the control). Secondary observation: the
`reset_paired_only` variant is init-sensitive at N=1000 (1.088 / 1.101, out of band) while
`reset_joint` is stable at both budgets — an additional argument for the full-objective
variant. Caveats: Delphes only; only a ±5 % calibration perturbation was probed; the recipe
remains a **proposal** for the CMS arm (it still needs the CMS-side paired sample and the
conditional width/bias + correlation acceptance panel)."""
assert anchor in t
t = t.replace(anchor, anchor + "\n\n" + q8)

# 2) at-a-glance row for Q8
old_row = "| Q7 | is the marginal weight the limiter? | **no** - the weight is inert (max effect 0.010); the limiter is the amplitude **start point**: re-init at the declared calibration + full objective + paired term gives **1.035 [1.029,1.042] in band every seed** |"
new_row = old_row + "\n| Q8 | is the Q7 width recipe init-robust? | **yes** - three init families agree to <=0.003; reset_joint 1.034-1.037 in band every seed at both budgets, marginals non-inferior |"
assert old_row in t
t = t.replace(old_row, new_row)

# 3) exec summaries
old_cn = "宽度落在 **1.035 [1.029,1.042]（每个种子都在带内）**。这就是下一支 CMS 训练的具体配方。"
new_cn = "宽度落在 **1.035 [1.029,1.042]（每个种子都在带内）**；Q8 用两个新的随机初始化 family 复现（三个 family 在 N=all 一致到 ≤0.003，每个种子都在带内、边际 gauges 非劣）——这就是下一支 CMS 训练的具体配方。"
assert old_cn in t
t = t.replace(old_cn, new_cn)

old_en = """which is the concrete recipe for the next CMS
arm."""
new_en = """which is the concrete recipe for the next CMS
arm; Q8 replicated it across two further random-init families (three families agree to
<=0.003, every seed in band, marginals non-inferior)."""
assert old_en in t
t = t.replace(old_en, new_en)

# 4) section 9.4 step 1 becomes "done/replicated -> port"
old_step1 = """1. **Replicate the Q7 recipe on the bench with a different random-init family** (the recipe
   is post-hoc): keep the full joint objective, add the paired reconstruction term on the
   calibration subset, and **re-initialise the response amplitude at the declared
   calibration** (the hand-calibrated 1.10 kernel as the phase initialisation, not as a
   frozen target). Acceptance = conditional width ratio in [0.9,1.1] on every seed, with
   the conditional panel plus the mu-/mu+ correlation test, and marginal gauges not worse
   than the Q7 tolerance."""
new_step1 = """1. **Bench part is done (Q7 + Q8).** Keep the full joint objective, add the paired
   reconstruction term on the calibration subset, and **re-initialise the response amplitude
   at the declared calibration** (the hand-calibrated 1.10 kernel as the phase
   initialisation, not as a frozen target). Q8 shows the width lands at 1.034-1.037 in band
   on every seed across three init families, with marginal gauges non-inferior — so this is
   ready to port."""
assert old_step1 in t
t = t.replace(old_step1, new_step1)

p.write_text(t, encoding="utf-8")
print("Q8 integrated into report")
