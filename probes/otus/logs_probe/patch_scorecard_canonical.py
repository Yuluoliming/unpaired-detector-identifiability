from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/response_scorecard.py")
t = p.read_text(encoding="utf-8")
old = '''            "within_robust_over_required": ratio,
            # Deprecated misnomer; kept so pre-2026-10-06 readers keep working.
            "within_std_over_required": ratio,
            "sigma_noise_only_gev": sigma_only,'''
new = '''            "within_robust_over_required": ratio,
            # Deprecated misnomer; kept so pre-2026-10-06 readers keep working.
            "within_std_over_required": ratio,
            # CANONICAL width ratio (decision 2026-10-19, docs/width_estimator_decision_2026-10-19.md):
            # variance-consistent conditional RMS vs the variance-excess target, the same
            # functional form on both sides. This is the ratio to headline; the robust ratio
            # above is a cross-check whose target uses a quadrature difference of robust widths.
            "sigma_noise_only_over_required": (
                sigma_only / float(ref["required_std_gev"])
                if ref.get("required_std_gev") else float("nan")
            ),
            "sigma_noise_only_gev": sigma_only,'''
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("scorecard canonical ratio added")
