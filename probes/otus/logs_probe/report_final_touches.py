from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old = "| `fig5_diagnostic_power.png` | encoder metric vs response width, and marginal-vs-paired effect sizes for destroyed correspondence |"
new = """| `fig5_diagnostic_power.png` | encoder metric vs response width, and marginal-vs-paired effect sizes for destroyed correspondence |
| `fig6_width_recipe.png` | Q5+Q7 conditional-width ratio by regime: marginal-only, joint, staged freeze, collapsed optimum, and the two reset arms that land in band |"""
assert old in t
t = t.replace(old, new)
# Unfinished section: add Q7 replication item
old_un = """* Contract tests added: `tests/test_bench_common.py` (9 cases)."""
new_un = """* Contract tests added: `tests/test_bench_common.py` (9 cases).
* Q7 (staged/re-weighted objective) was pre-declared in the plan after Q5 and run as a
  separate script; its pre-declared hypothesis was refuted (kept in the record) and its
  reset-arm recipe is post-hoc pending a different-seed replication on the bench.
* The Q7 script and Q5's model classes do not write re-scorable checkpoints for every arm
  (Q7 does retain the nine marginal-only checkpoints under `staged_calibration/parts/`);
  the primary artefacts are `results.json` + `RESULTS.md`."""
assert old_un in t
t = t.replace(old_un, new_un)
p.write_text(t, encoding="utf-8")
print("report figures + unfinished updated")
