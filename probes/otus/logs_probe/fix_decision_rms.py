from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/width_estimator_decision.py")
t = p.read_text(encoding="utf-8")

# fix the RMS bootstrap: resample the per-event VARIANCE and take sqrt(mean), not mean of std
old = '''def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int, lower: float = 0.025,
                 upper: float = 0.975) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.array(
        [np.mean(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    )
    return float(np.mean(values)), float(np.quantile(draws, lower)), float(np.quantile(draws, upper))'''
new = '''def bootstrap_rms(per_event_var: np.ndarray, n_boot: int, seed: int,
                  lower: float = 0.025, upper: float = 0.975) -> tuple[float, float, float]:
    """Bootstrap of the variance-consistent RMS: sqrt(mean per-event variance)."""
    per_event_var = np.asarray(per_event_var, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.array([
        np.sqrt(np.mean(per_event_var[rng.integers(0, len(per_event_var), len(per_event_var))]))
        for _ in range(n_boot)
    ])
    return float(np.sqrt(np.mean(per_event_var))), float(np.quantile(draws, lower)), float(
        np.quantile(draws, upper)
    )


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int, lower: float = 0.025,
                 upper: float = 0.975) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.array(
        [np.mean(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    )
    return float(np.mean(values)), float(np.quantile(draws, lower)), float(np.quantile(draws, upper))'''
assert old in t
t = t.replace(old, new, 1)

old = '''        per_event_var = matrix.var(axis=1, ddof=1)
        per_event_std = np.sqrt(per_event_var)
        vars_sorted = np.sort(per_event_var)
        trim_count = int(round(TRIM_FRACTION * len(vars_sorted)))
        trimmed_var = vars_sorted[: len(vars_sorted) - max(trim_count, 1)]
        rms, rms_lo, rms_hi = bootstrap_ci(np.sqrt(per_event_var), args.bootstrap, args.seed + 1)
        mean_std, mean_lo, mean_hi = bootstrap_ci(per_event_std, args.bootstrap, args.seed + 2)
        robust = float(np.median([robust_half_width(row) for row in matrix]))
        entries = np.array([robust_half_width(row) for row in matrix])'''
new = '''        per_event_var = matrix.var(axis=1, ddof=1)
        per_event_std = np.sqrt(per_event_var)
        vars_sorted = np.sort(per_event_var)
        trim_count = int(round(TRIM_FRACTION * len(vars_sorted)))
        trimmed_var = vars_sorted[: len(vars_sorted) - max(trim_count, 1)]
        rms, rms_lo, rms_hi = bootstrap_rms(per_event_var, args.bootstrap, args.seed + 1)
        mean_std, mean_lo, mean_hi = bootstrap_ci(per_event_std, args.bootstrap, args.seed + 2)
        robust_values = np.array([robust_half_width(row) for row in matrix])
        robust = float(np.median(robust_values))'''
assert old in t
t = t.replace(old, new, 1)

# drop the unused helper
t = t.replace('''def adaptive_quantiles(values: np.ndarray) -> np.ndarray:
    """Quantiles of the per-event RMS width in a helper only (kept for the trim rule)."""
    return np.quantile(values, [0.16, 0.84])


''', '')
p.write_text(t, encoding="utf-8")
print("RMS bootstrap fixed")
