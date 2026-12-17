from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old1 = "**5.2 Even a 100 % response failure is not always seen by the primary metrics.** The"
new1 = "**5.2 Even a 100 % response failure is not always seen by the primary metrics (at these sample sizes, ~2k test events).** The"
assert old1 in t
t = t.replace(old1, new1)
old2 = """*Scope:* the marginal-metric blindness to width is measured at the bench test-split sizes
(~2k events); the project's CMS width reads used 200k events, so 5.6-5.7 are statements
about the bench sample size, while 5.1, 5.2 and 5.4 are structural."""
new2 = """*Scope:* the marginal-metric blindness to width is measured at the bench test-split sizes
(~2k events); the project's CMS width reads used 200k events, so 5.2, 5.6 and 5.7 are
sample-size statements, while 5.1 (exact permutation invariance), 5.3 (a statistic-level
limitation of the robust width), 5.4 (common-mode blindness of the single-muon width panel)
and 5.5 (definitional monotonicity of the encoder metric) are structural."""
assert old2 in t
t = t.replace(old2, new2)
p.write_text(t, encoding="utf-8")
print("patched 5.2 and scope")
