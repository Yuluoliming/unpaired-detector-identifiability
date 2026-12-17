from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_law_fit.py")
t = p.read_text(encoding="utf-8")

# module-level predictor (defined after truncation factor, before fitting helpers)
anchor = '''def load_cells() -> list[dict]:'''
addition = '''def predict_windowed(coefficient: float, cell: dict, params: dict) -> float:
    """Predicted window-matched robust resolution for a data cell."""
    raw = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
    low, high = WINDOW[cell["region"]]
    return raw * truncation_robust_factor(0.5 * (high - low), raw)


'''
t = t.replace(anchor, addition + anchor, 1)

# residuals in fit_surrogate
old = '''    def residuals(theta: np.ndarray) -> np.ndarray:
        params = theta_to_params(theta, family, base)
        values = []
        for cell, coefficient in zip(cells, coefficients):
            predicted = predicted_windowed(coefficient, cell, params)
            values.append(np.log(max(predicted, 1e-12) / cell["target_gev"]))
        return np.asarray(values) / FIT_REL_ERR'''
new = '''    def residuals(theta: np.ndarray) -> np.ndarray:
        params = theta_to_params(theta, family, base)
        values = []
        for cell, coefficient in zip(cells, coefficients):
            predicted = predict_windowed(coefficient, cell, params)
            values.append(np.log(max(predicted, 1e-12) / cell["target_gev"]))
        return np.asarray(values) / FIT_REL_ERR'''
assert old in t
t = t.replace(old, new, 1)

# evaluate_surrogate
old = '''    ratios = []
    for cell, coefficient in zip(cells, coefficients):
        predicted = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
        low, high = WINDOW[cell["region"]]
        predicted *= truncation_robust_factor(0.5 * (high - low), predicted)
        ratios.append(predicted / cell["target_gev"])'''
new = '''    ratios = []
    for cell, coefficient in zip(cells, coefficients):
        predicted = predict_windowed(coefficient, cell, params)
        ratios.append(predicted / cell["target_gev"])'''
assert old in t
t = t.replace(old, new, 1)

# remove the local closure in main (keep code simple: alias to module function)
old = '''    def predicted_windowed(coefficient: float, cell: dict, params: dict) -> float:
        raw = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
        low, high = WINDOW[cell["region"]]
        return raw * truncation_robust_factor(0.5 * (high - low), raw)

'''
assert old in t
t = t.replace(old, "", 1)

p.write_text(t, encoding="utf-8")
print("fixed predictor scope")
