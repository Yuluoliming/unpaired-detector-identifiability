from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_shape_scan.py")
t = p.read_text(encoding="utf-8")
old = """def deviations(measured: dict, targets: dict) -> dict:
    jpsi = float(np.sqrt(measured["jpsi"]["within_variance_gev2"])) / targets["jpsi"] - 1.0
    z = float(np.sqrt(measured["z"]["within_variance_gev2"])) / targets["z"] - 1.0"""
new = """def deviations(measured: dict, targets: dict) -> dict:
    # The project's scorecard compares the mean per-event within-z std (within_std_mean)
    # to required_std; use the same convention here and report the variance convention only
    # as a diagnostic (it is dominated by rare high-sigma events).
    jpsi = measured["jpsi"]["within_std_gev"] / targets["jpsi"] - 1.0
    z = measured["z"]["within_std_gev"] / targets["z"] - 1.0"""
assert old in t
t = t.replace(old, new, 1)
old = """    for key in ("jpsi", "z"):
        measured_width = float(np.sqrt(measured_unit[key]["within_variance_gev2"]))
        additivity[key] = float(np.sqrt(variance[key].sum()) / measured_width - 1.0)"""
new = """    for key in ("jpsi", "z"):
        measured_width = float(np.sqrt(measured_unit[key]["within_variance_gev2"]))
        additivity[key] = float(np.sqrt(variance[key].sum()) / measured_width - 1.0)"""
assert old in t  # unchanged, keep variance diagnostic
t = t.replace('"Additivity of the independent (|eta| x pT) group decomposition vs a single decode: "',
              '"Variance additivity of the independent (|eta| x pT) group decomposition vs a single decode "\\n(diagnostic only; the deviations below use the scorecard\'s mean-std convention): "')
p.write_text(t, encoding="utf-8")
print("scan convention patched")
