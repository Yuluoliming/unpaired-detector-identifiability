from pathlib import Path
p = Path("scripts_joint/structured_shape_feasibility.py")
t = p.read_text(encoding="utf-8")

# after additivity check, define normalised 1S prediction
old = """    observed = relative_deviations(measured_unit, targets)"""
new = """    # The fitted 1S sigma does not decompose additively across groups (the Gaussian-equivalent
    # width of a convolution is not additive, and the per-group contributions are ill-conditioned).
    # Calibrate the decomposition instead: predict 1S relative to its measured unit value using
    # the same sqrt(sum f^2 U) law, which reproduces the exact linear 1S(s) measured by the ladder.
    upsilon_unit_sigma = float(measured_unit["upsilon1s"]["sigma_gev"])
    upsilon_unit_weight = float(variance_contributions["upsilon1s"].sum())
    upsilon_linear = float(
        np.dot(upsilon_unit_sigma * np.ones(1), np.ones(1))
    )  # placeholder kept explicit: unit value is the normalisation

    def predicted_targets(factors: np.ndarray) -> np.ndarray:
        flat = factors.ravel() ** 2
        jpsi = np.sqrt(max(A[0] @ flat, 1e-30))
        z = np.sqrt(max(A[1] @ flat, 1e-30))
        upsilon = upsilon_unit_sigma * np.sqrt(max(A[2] @ flat, 1e-30) / upsilon_unit_weight)
        return np.asarray([jpsi, z, upsilon])

    observed = relative_deviations(measured_unit, targets)"""
assert old in t
t = t.replace(old, new, 1)

# replace the two prediction sites
old = """    def worst_for_factors(factors: np.ndarray) -> float:
        predicted = np.sqrt(np.maximum(A @ (factors.ravel() ** 2), 1e-30))
        ratios = predicted / np.asarray([targets["jpsi"], targets["z"], targets["upsilon1s"]])
        return float(np.max(np.abs(ratios - 1.0)))"""
new = """    def worst_for_factors(factors: np.ndarray) -> float:
        predicted = predicted_targets(factors)
        ratios = predicted / np.asarray([targets["jpsi"], targets["z"], targets["upsilon1s"]])
        return float(np.max(np.abs(ratios - 1.0)))"""
assert old in t
t = t.replace(old, new, 1)

old = """        def objective(raw: np.ndarray) -> float:
            factors = np.repeat(raw, 2) if raw.size == n_eta else raw
            predicted = np.sqrt(np.maximum(A @ (factors**2), 1e-30))"""
new = """        def objective(raw: np.ndarray) -> float:
            factors = np.repeat(raw, 2) if raw.size == n_eta else raw
            predicted = predicted_targets(factors.copy())"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("normalised 1S prediction installed")
