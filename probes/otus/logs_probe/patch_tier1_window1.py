from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_law_fit.py")
t = p.read_text(encoding="utf-8")

# A. window constants + truncation factor
old = '''DRAWS = 32
BOOTSTRAP = 200
CELL_TABLE = REPO_ROOT / "outputs" / "cms_Joint" / "resolution_kernel" / "kernel_spec_recommended.json"
FIT_REGION = "jpsi"
CHECK_REGION = "z"
FIT_REL_ERR = 0.08'''
new = '''DRAWS = 32
BOOTSTRAP = 200
CELL_TABLE = REPO_ROOT / "outputs" / "cms_Joint" / "resolution_kernel" / "kernel_spec_recommended.json"
FIT_REGION = "jpsi"
CHECK_REGION = "z"
FIT_REL_ERR = 0.08
# The CMS samples are mass-window selected. The model comparison must apply the SAME selection
# to the decoded events: the response is evaluated on the observable (selected) population.
WINDOW = {"jpsi": (3.0369, 3.1569), "z": (70.0, 110.0)}
_TRUNC_GRID = None


def truncation_robust_factor(half_window: float, width: float) -> float:
    """Robust half-width of N(0, width) truncated to +-half_window, divided by width.

    A decoded event is "observed" only if its mass falls inside the data selection window; the
    window therefore shrinks the measured robust width by this factor. `1.0` when the window is
    wide compared with the response.
    """
    global _TRUNC_GRID
    if width <= 0.0 or not np.isfinite(width):
        return 1.0
    if _TRUNC_GRID is None:
        rng = np.random.default_rng(12345)
        sample = np.sort(rng.standard_normal(400_000))
        grid = np.exp(np.linspace(np.log(0.05), np.log(12.0), 160))
        factors = []
        for a in grid:
            inside = sample[np.abs(sample) <= a]
            if len(inside) < 50:
                factors.append(1.0)
            else:
                q16, q84 = np.quantile(inside, [0.16, 0.84])
                factors.append(float((q84 - q16) / 2.0))
        _TRUNC_GRID = (grid, np.asarray(factors))
    grid, factors = _TRUNC_GRID
    return float(np.interp(half_window / width, grid, factors, left=1.0, right=1.0))'''
assert old in t
t = t.replace(old, new, 1)

# C. current_widths returns unwindowed + windowed
old = '''    def current_widths(params: dict, draws: int = 16):
        patch_model(model, params)
        out = {}
        for region in ("jpsi", "z"):
            matrix, _sigma = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=draws, batch_size=8192, device=device, seed=args.seed,
            )
            out[region] = matrix
        widths = []
        for cell in cells:
            matrix = out[cell["region"]]
            decoded = matrix[cell["mask"]].reshape(-1)
            robust = robust_half_width(decoded) if len(decoded) > 2 else 0.0
            cond = float(np.sqrt(max(robust**2 - cell["prior_robust"]**2, 0.0)))
            widths.append(cond)
        return widths, out

    widths0, _ = current_widths(base)
    coefficients = [width / max(np.sqrt(cell_x(base, cell)), 1e-12) for width, cell in zip(widths0, cells)]'''
new = '''    def current_widths(params: dict, draws: int = 16):
        patch_model(model, params)
        out = {}
        for region in ("jpsi", "z"):
            matrix, _sigma = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=draws, batch_size=8192, device=device, seed=args.seed,
            )
            out[region] = matrix
        raw_widths, windowed_widths = [], []
        for cell in cells:
            matrix = out[cell["region"]]
            decoded = matrix[cell["mask"]].reshape(-1)
            raw = robust_half_width(decoded) if len(decoded) > 2 else 0.0
            low, high = WINDOW[cell["region"]]
            inside = decoded[(decoded >= low) & (decoded <= high)]
            windowed = robust_half_width(inside) if len(inside) > 50 else raw
            raw_widths.append(float(np.sqrt(max(raw**2 - cell["prior_robust"]**2, 0.0))))
            windowed_widths.append(
                float(np.sqrt(max(windowed**2 - cell["prior_robust"]**2, 0.0)))
            )
        return raw_widths, windowed_widths, out

    widths0, windowed0, _ = current_widths(base)
    coefficients = [width / max(np.sqrt(cell_x(base, cell)), 1e-12)
                    for width, cell in zip(widths0, cells)]

    def predicted_windowed(coefficient: float, cell: dict, params: dict) -> float:
        raw = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
        low, high = WINDOW[cell["region"]]
        return raw * truncation_robust_factor(0.5 * (high - low), raw)'''
assert old in t
t = t.replace(old, new, 1)

# D. fit residuals use predicted_windowed
old = '''    def residuals(theta: np.ndarray) -> np.ndarray:
        params = theta_to_params(theta, family, base)
        values = []
        for cell, coefficient in zip(cells, coefficients):
            predicted = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
            values.append(np.log(max(predicted, 1e-12) / cell["target_gev"]))
        return np.asarray(values) / FIT_REL_ERR'''
new = '''    def residuals(theta: np.ndarray) -> np.ndarray:
        params = theta_to_params(theta, family, base)
        values = []
        for cell, coefficient in zip(cells, coefficients):
            predicted = predicted_windowed(coefficient, cell, params)
            values.append(np.log(max(predicted, 1e-12) / cell["target_gev"]))
        return np.asarray(values) / FIT_REL_ERR'''
assert old in t
t = t.replace(old, new, 1)

# E. evaluate_surrogate uses window-matched prediction
old = '''    ratios = []
    for cell, coefficient in zip(cells, coefficients):
        predicted = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
        ratios.append(predicted / cell["target_gev"])'''
new = '''    ratios = []
    for cell, coefficient in zip(cells, coefficients):
        predicted = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
        low, high = WINDOW[cell["region"]]
        predicted *= truncation_robust_factor(0.5 * (high - low), predicted)
        ratios.append(predicted / cell["target_gev"])'''
assert old in t
t = t.replace(old, new, 1)

# F/G. validate() window-matched
old = '''    def validate(params: dict) -> dict:
        patch_model(model, params)
        rows = []
        for region in ("jpsi", "z"):
            matrix = decode_matrix(model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                                   device, args.seed)
            for cell in cells:
                if cell["region"] != region:
                    continue
                decoded = matrix[cell["mask"]].reshape(-1)
                robust = robust_half_width(decoded) if len(decoded) > 2 else 0.0
                cond = float(np.sqrt(max(robust**2 - cell["prior_robust"]**2, 0.0)))
                rows.append({**{key: cell[key] for key in (
                    "region", "eta_low", "eta_high", "pt_low", "pt_high", "mean_pt",
                    "target_gev", "n_used")},
                    "model_gev": cond, "ratio": cond / cell["target_gev"]})
        return rows'''
new = '''    def validate(params: dict) -> dict:
        patch_model(model, params)
        rows = []
        for region in ("jpsi", "z"):
            matrix = decode_matrix(model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                                   device, args.seed)
            low, high = WINDOW[region]
            for cell in cells:
                if cell["region"] != region:
                    continue
                decoded = matrix[cell["mask"]].reshape(-1)
                inside = decoded[(decoded >= low) & (decoded <= high)]
                robust = robust_half_width(inside) if len(inside) > 50 else 0.0
                cond = float(np.sqrt(max(robust**2 - cell["prior_robust"]**2, 0.0)))
                rows.append({**{key: cell[key] for key in (
                    "region", "eta_low", "eta_high", "pt_low", "pt_high", "mean_pt",
                    "target_gev", "n_used")},
                    "model_gev": cond, "ratio": cond / cell["target_gev"]})
        return rows'''
assert old in t
t = t.replace(old, new, 1)

p.write_text(t, encoding="utf-8")
print("patched part A")
