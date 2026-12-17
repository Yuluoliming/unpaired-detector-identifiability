from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_shape_scan.py")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
# line 413 (1-based) is broken
assert "Variance additivity of the independent" in lines[412]
lines[412] = (
    '        "Variance additivity of the independent (|eta| x pT) group decomposition vs a single decode "\n'
    '        "(diagnostic only; the deviations below use the scorecard\'s mean-std convention): "\n'
)
p.write_text("".join(lines), encoding="utf-8")
print("fixed")
