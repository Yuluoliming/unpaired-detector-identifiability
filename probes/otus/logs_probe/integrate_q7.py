from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")

# 1) at-a-glance Q5 row
old = "| Q5 | how many paired events fix the forward width? | data sufficient at **N~1000** (supervised 1.048 in band) but the joint marginal+paired objective plateaus at **0.926 [0.881,0.950]** - the objective composition, not the budget, is the limit |"
new = "| Q5 | how many paired events fix the forward width? | data sufficient at **N~1000**; joint objective plateaus at **0.926 [0.881,0.950]** |\n| Q7 | is the marginal weight the limiter? | **no** - the weight is inert (max effect 0.010); the limiter is the amplitude **start point**: re-init at the declared calibration + full objective + paired term gives **1.035 [1.029,1.042] in band every seed** |"
assert old in t
t = t.replace(old, new)

# 2) Chinese exec summary forward-width clause
old_cn = """前向 width 的
Q5 结果更具体：**~1000 对配对信息就足以让监督拟合进入 [0.9,1.1]，真正限制它的是边际目标本身**
（marginal+paired 联合目标停在 0.926 [0.881,0.950]）——所以下一步不是收集更多配对，而是改目标组成
（分阶段/降权边际项）。"""
new_cn = """前向 width 的
Q5/Q7 结果更具体：**~1000 对配对信息就足以让监督拟合进入 [0.9,1.1]；联合目标停在 0.926
[0.881,0.950]，而 Q7 证明症结不是边际目标的“拖拽”（改边际权重完全无效，最大影响 0.010），
而是幅度训练从 collapse 后的盆地继续**——把幅度在声明校准处重新初始化、保留全目标并加配对项，
宽度落在 **1.035 [1.029,1.042]（每个种子都在带内）**。这就是下一支 CMS 训练的具体配方。"""
assert old_cn in t
t = t.replace(old_cn, new_cn)

# 3) English exec summary clause
old_en = """for the forward
width ~1000 pairs are sufficient for a supervised fit and the limit is the *marginal objective
itself* (joint objective plateaus at 0.926 [0.881,0.950]) - so the next arm should change the
objective composition, not collect more pairs."""
new_en = """for the forward
width ~1000 pairs are sufficient; the joint objective plateaus at 0.926 [0.881,0.950], and Q7
showed the cause is not the marginal term's drag (changing its weight is inert, max effect
0.010) but the amplitude's start point - re-initialising the amplitude at the declared
calibration while keeping the full objective plus the paired term lands the width at
**1.035 [1.029,1.042], in band on every seed**, which is the concrete recipe for the next CMS
arm."""
assert old_en in t
t = t.replace(old_en, new_en)

# 4) section 9.1 last sentence
old91 = """Distribution-level unfolding with a supplied/measured kernel works
where the per-event map cannot (S7)."""
new91 = """Distribution-level unfolding with a supplied/measured kernel works
where the per-event map cannot (S7). Q7 then located the forward-width fix: not the marginal
weight (inert) but the amplitude start point, with a declared-calibration re-init landing
the width in band on every seed (S6.6)."""
assert old91 in t
t = t.replace(old91, new91)

# 5) section 9.2 stop-doing bullet about staged objective (now moot) - none references staging; keep.
# 6) section 9.4 recommendation rewrite
start = t.index("**9.4 The next training experiment, concretely")
end = t.index("## Figures")
old94 = t[start:end]
new94 = """**9.4 The next training experiment, concretely (written after Q5 and Q7 landed).** Q5 plus
Q7 give a specific recipe rather than a direction: the pairing information is sufficient at
N ~ 1000, the marginal weight is inert (Q7), and the binding factor is the amplitude start
point. The next arm should therefore:

1. **Replicate the Q7 recipe on the bench with a different random-init family** (the recipe
   is post-hoc): keep the full joint objective, add the paired reconstruction term on the
   calibration subset, and **re-initialise the response amplitude at the declared
   calibration** (the hand-calibrated 1.10 kernel as the phase initialisation, not as a
   frozen target). Acceptance = conditional width ratio in [0.9,1.1] on every seed, with
   the conditional panel plus the mu-/mu+ correlation test, and marginal gauges not worse
   than the Q7 tolerance.
2. **Then port it to `scripts_joint/joint_trainer.py`** as a declared-weight
   `D(z_i) = x_i` term on a small calibration subset, with the amplitude re-init before the
   calibration phase, and run it on CMS with ~10^3 CMS-simulation pairs. Producing that
   sample is a data task on the Linux VM; the alternative is a declared Delphes surrogate
   with the domain-shift caveat. This is the research programme's "simulation-assisted
   branch" and the only route that makes the forward width learned rather than hand-set.
3. **Keep the hand-calibrated 1.10 kernel as the declared calibration** (the number to
   beat: 0.995-1.007x Upsilon width), and keep the encoder metric retired as a headline.
4. **Replicate any new main claim across at least five training seeds** before quoting it
   (Q4 is the template).

"""
t = t[:start] + new94 + t[end:]

p.write_text(t, encoding="utf-8")
print("report Q7 integration done")
