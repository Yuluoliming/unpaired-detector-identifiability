from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old1 = """**6.1 The marginal-only decoder does not produce the width at all.** Pooled conditional
width ratio = **0.127** (per-seed 0.203 / 0.053 / 0.125; per-sample J/psi 0.131, Upsilon 0.157,
Z 0.045; mean bias +0.008 card sigma; within-event decoded-mass ratio 0.037). This is
worse than the CMS model's learned 0.78-0.87 because this decoder is *deterministic* - it
has no stochastic channel to collapse, so its "conditional width" is only what the mean
transport happens to produce. The quantitative transferable statement is the sign and the
mechanism, not the magnitude: **the marginal objective by itself does not establish the
conditional width.**"""
new1 = """**6.1 The marginal-only decoder does not produce the width at all.** Pooled conditional
width ratio = **0.127** (per-seed 0.203 / 0.053 / 0.125; per-sample J/psi 0.131, Upsilon 0.157,
Z 0.045; mean bias +0.008 card sigma; within-event decoded-mass ratio 0.037). The decoder
has a learned per-muon stochastic width channel (`SigmaDecoder`) and the marginal objective
drove it to its **lower clamp** - the same amplitude collapse as the CMS arm (memory
S1.48-1.50), but more extreme. **The marginal objective by itself does not establish the
conditional width.**"""
assert old1 in t
t = t.replace(old1, new1)
old2 = """**6.2 Pairing restores the width almost immediately - and then the marginal objective
drags it back.** `marginal_plus_pairs(N)` pooled conditional width ratio"""
new2 = """**6.2 Pairing restores the width - and then the marginal objective drags it back.**
`marginal_plus_pairs(N)` pooled conditional width ratio"""
assert old2 in t
t = t.replace(old2, new2)
old3 = """The curve is non-monotone (a small-N overfitting hump at 10-25) and settles on a
**0.87-0.93 plateau**: the paired term pulls the width toward 1, the marginal term pulls it
back down."""
new3 = """The 1.055 at N=25 is a **small-N overfitting hump, not the signal** (the curve is
non-monotone, and the paired-only arm needs N~1000 to reach the band); what the curve shows
is a **0.87-0.93 plateau** where the paired term pulls the width toward 1 and the marginal
term pulls it back down."""
assert old3 in t
t = t.replace(old3, new3)
p.write_text(t, encoding="utf-8")
print("report Q5 corrections applied")
