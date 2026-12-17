from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old_cn = """**结论：encoder 不应再以"逐事例反演比 identity 好"为目标；反演交付应改为分布级 unfolding（本夜
已证明 W1 可降 1.9-3.0 倍）+ 给定核的后验抽样，前向 width 问题应改为"声明校准 + 条件面板认证"或
"配对校准信息预算"决定。** Q2 的配对预算在 ~250-500 对即饱和——配对买到的不是更好的点预测，而是
可校准的后验宽度。"""
new_cn = """**结论：encoder 不应再以"逐事例反演比 identity 好"为目标；反演交付应改为分布级 unfolding（本夜
已证明 W1 可降 1.9-3.0 倍）+ 给定核的后验抽样。** Q2 的配对预算在 ~250-500 对即饱和——配对买到的
不是更好的点预测，而是可校准的后验宽度（N≥1000-2500 时 coverage/pull 全部通过）。前向 width 的
Q5 结果更具体：**~1000 对配对信息就足以让监督拟合进入 [0.9,1.1]，真正限制它的是边际目标本身**
（marginal+paired 联合目标停在 0.926 [0.881,0.950]）——所以下一步不是收集更多配对，而是改目标组成
（分阶段/降权边际项）。CMS 端 Q4 种子复现：五个种子的 1S/CMS = 0.699-0.847（均值 0.777，标准差
0.058），方向上的"明显低于 CMS"稳健，但 **0.782 不是种子稳定值，必须引用区间/均值**。"""
assert old_cn in t
t = t.replace(old_cn, new_cn)
old_en = """reframed as distribution-level unfolding (measured here: 1.9-3.0x W1 improvement, impossible
per event) plus kernel-conditioned posterior sampling, and the forward width question becomes
"declared calibration certified by the conditional panel" or "paired-calibration budget"
(saturated at ~250-500 pairs, which buy a calibrated posterior, not a better point estimate)."""
new_en = """reframed as distribution-level unfolding (measured here: 1.9-3.0x W1 improvement, impossible
per event) plus kernel-conditioned posterior sampling; pairing saturates at ~250-500 events for
a point inverse but buys a calibrated posterior (bands pass at N>=1000-2500); for the forward
width ~1000 pairs are sufficient for a supervised fit and the limit is the *marginal objective
itself* (joint objective plateaus at 0.926 [0.881,0.950]) - so the next arm should change the
objective composition, not collect more pairs. The CMS seed replication gives 1S/CMS =
0.699-0.847 (mean 0.777, std 0.058): the "clearly below CMS" direction is robust, the value
0.782 is not seed-stable and must be quoted as a range."""
assert old_en in t
t = t.replace(old_en, new_en)
p.write_text(t, encoding="utf-8")
print("top summary updated")
