from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_law_fit.py")
t = p.read_text(encoding="utf-8")

# 1) draws-aware current_widths
old = '''    def current_widths(params: dict):
        patch_model(model, params)
        out = {}
        for region in ("jpsi", "z"):
            matrix = decode_matrix(model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                                   device, args.seed)
            out[region] = matrix'''
new = '''    def current_widths(params: dict, draws: int = 16):
        patch_model(model, params)
        out = {}
        for region in ("jpsi", "z"):
            matrix, _sigma = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=draws, batch_size=8192, device=device, seed=args.seed,
            )
            out[region] = matrix'''
assert old in t
t = t.replace(old, new, 1)

# 2) store refit coefficients and use them in CV
old = '''        result = fit_surrogate(fit_cells, base, family, fit_coeffs_new)
        result["refit"] = True
        fits[family] = result'''
new = '''        result = fit_surrogate(fit_cells, base, family, fit_coeffs_new)
        result["refit"] = True
        result["coefficients"] = fit_coeffs_new
        fits[family] = result'''
assert old in t
t = t.replace(old, new, 1)

old = '''        for index in range(len(fit_cells)):
            train = [cell for j, cell in enumerate(fit_cells) if j != index]
            train_coeffs = [coefficient for j, coefficient in enumerate(fit_coeffs) if j != index]
            sub = fit_surrogate(train, base, family, train_coeffs)
            held = fit_cells[index]
            predicted = (
                fits[family]["theta"] and None
            )  # placeholder, replaced below
            coefficient = fit_coeffs[index]
            predicted = coefficient * np.sqrt(max(cell_x(sub["params"], held), 0.0))
            errors.append(np.log(predicted / held["target_gev"]))'''
new = '''        coefficients_family = fits[family]["coefficients"]
        for index in range(len(fit_cells)):
            train = [cell for j, cell in enumerate(fit_cells) if j != index]
            train_coeffs = [coefficient for j, coefficient in enumerate(coefficients_family) if j != index]
            sub = fit_surrogate(train, base, family, train_coeffs)
            held = fit_cells[index]
            coefficient = coefficients_family[index]
            predicted = coefficient * np.sqrt(max(cell_x(sub["params"], held), 0.0))
            errors.append(np.log(predicted / held["target_gev"]))'''
assert old in t
t = t.replace(old, new, 1)

# 3) hoist required widths once and make canonical_readout draw-aware
old = '''    # ------------------- amplitude recalibration (split-1 -> split-2) --------
    def canonical_readout(params: dict) -> dict:
        patch_model(model, params)
        result = {}
        for split in ("val", "test"):
            x_mass = ladder.mass8(np.asarray(arrays["jpsi"]["x_" + split], dtype=np.float64))
            z_mass_j = ladder.mass8(np.asarray(arrays["jpsi"]["z_" + split], dtype=np.float64))
            required_j, required_j_lo, required_j_hi = required_std(x_mass, z_mass_j, rng)
            matrix_j = decode_matrix(model, np.asarray(arrays["jpsi"]["z_" + split], dtype=np.float64),
                                     device, args.seed + (0 if split == "val" else 1))
            delivered_j, delivered_j_lo, delivered_j_hi = bootstrap_rms(
                matrix_j.var(axis=1, ddof=1), rng)
            x_mass = ladder.mass8(np.asarray(arrays["z"]["x_" + split], dtype=np.float64))
            z_mass_z = ladder.mass8(np.asarray(arrays["z"]["z_" + split], dtype=np.float64))
            required_z, required_z_lo, required_z_hi = required_std(x_mass, z_mass_z, rng)
            matrix_z = decode_matrix(model, np.asarray(arrays["z"]["z_" + split], dtype=np.float64),
                                     device, args.seed + (10 if split == "val" else 11))
            delivered_z, delivered_z_lo, delivered_z_hi = bootstrap_rms(
                matrix_z.var(axis=1, ddof=1), rng)
            result[split] = {
                "jpsi": {
                    "required_gev": required_j, "required_ci": [required_j_lo, required_j_hi],
                    "delivered_gev": delivered_j, "delivered_ci": [delivered_j_lo, delivered_j_hi],
                    "ratio": delivered_j / required_j,
                    "ratio_ci": [delivered_j_lo / required_j, delivered_j_hi / required_j],
                },
                "z": {
                    "required_gev": required_z, "required_ci": [required_z_lo, required_z_hi],
                    "delivered_gev": delivered_z, "delivered_ci": [delivered_z_lo, delivered_z_hi],
                    "ratio": delivered_z / required_z,
                    "ratio_ci": [delivered_z_lo / required_z, delivered_z_hi / required_z],
                },
            }
        return result

    raw = canonical_readout(best["params"])'''
new = '''    # ------------------- amplitude recalibration (split-1 -> split-2) --------
    # required widths do not depend on the response: compute them once.
    required = {}
    for split in ("val", "test"):
        required[split] = {}
        for region in ("jpsi", "z"):
            x_mass = ladder.mass8(np.asarray(arrays[region]["x_" + split], dtype=np.float64))
            z_mass = ladder.mass8(np.asarray(arrays[region]["z_" + split], dtype=np.float64))
            required[split][region] = required_std(x_mass, z_mass, rng)

    def canonical_readout(params: dict, draws: int = 32) -> dict:
        patch_model(model, params)
        result = {}
        for split in ("val", "test"):
            result[split] = {}
            for region in ("jpsi", "z"):
                z_values = np.asarray(arrays[region]["z_" + split], dtype=np.float64)
                matrix, _sigma = ladder.decode_with_sigma(
                    model, z_values, draws=draws, batch_size=8192, device=device,
                    seed=args.seed + (0 if split == "val" else 1),
                )
                delivered, delivered_lo, delivered_hi = bootstrap_rms(
                    matrix.var(axis=1, ddof=1), rng)
                required_value, required_lo, required_hi = required[split][region]
                result[split][region] = {
                    "required_gev": required_value,
                    "required_ci": [required_lo, required_hi],
                    "delivered_gev": delivered,
                    "delivered_ci": [delivered_lo, delivered_hi],
                    "ratio": delivered / required_value,
                    "ratio_ci": [delivered_lo / required_value, delivered_hi / required_value],
                }
        return result

    raw = canonical_readout(best["params"], draws=32)'''
assert old in t
t = t.replace(old, new, 1)

# 4) assessment readout draws
t = t.replace('    assessment = canonical_readout(scaled)\n',
              '    assessment = canonical_readout(scaled, draws=32)\n')

# 5) sensitivity readout uses 8 draws and hoisted required
old = '''        params = deepcopy(best["params"])
        params.update(override)
        raw_variant = canonical_readout(params)
        scale_variant = 0.5 * (
            raw_variant["val"]["jpsi"]["required_gev"] / raw_variant["val"]["jpsi"]["delivered_gev"]
            + raw_variant["val"]["z"]["required_gev"] / raw_variant["val"]["z"]["delivered_gev"]
        )'''
new = '''        params = deepcopy(best["params"])
        params.update(override)
        raw_variant = canonical_readout(params, draws=8)
        scale_variant = 0.5 * (
            raw_variant["val"]["jpsi"]["required_gev"] / raw_variant["val"]["jpsi"]["delivered_gev"]
            + raw_variant["val"]["z"]["required_gev"] / raw_variant["val"]["z"]["delivered_gev"]
        )'''
assert old in t
t = t.replace(old, new, 1)

old = '''        patch_model(model, scaled_variant)
        test = {}
        for region in ("jpsi", "z"):
            matrix = decode_matrix(model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                                   device, args.seed + 20)
            delivered = float(np.sqrt(np.mean(matrix.var(axis=1, ddof=1))))
            required = scaled_variant  # placeholder
            x_mass = ladder.mass8(np.asarray(arrays[region]["x_test"], dtype=np.float64))
            z_mass = ladder.mass8(np.asarray(arrays[region]["z_test"], dtype=np.float64))
            required_value = float(np.sqrt(max(np.var(x_mass) - np.var(z_mass), 0.0)))
            test[region] = {"delivered_gev": delivered, "required_gev": required_value,
                            "ratio": delivered / required_value}'''
new = '''        patch_model(model, scaled_variant)
        test = {}
        for region in ("jpsi", "z"):
            matrix, _sigma = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=8, batch_size=8192, device=device, seed=args.seed + 20,
            )
            delivered = float(np.sqrt(np.mean(matrix.var(axis=1, ddof=1))))
            required_value = required["test"][region][0]
            test[region] = {"delivered_gev": delivered, "required_gev": required_value,
                            "ratio": delivered / required_value}'''
assert old in t
t = t.replace(old, new, 1)

p.write_text(t, encoding="utf-8")
print("patched tier1_law_fit")
