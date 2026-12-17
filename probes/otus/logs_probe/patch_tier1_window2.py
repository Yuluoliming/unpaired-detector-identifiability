from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_law_fit.py")
t = p.read_text(encoding="utf-8")

# 1) windowed delivered in canonical_readout
old = '''                delivered, delivered_lo, delivered_hi = bootstrap_rms(
                    matrix.var(axis=1, ddof=1), rng)
                required_value, required_lo, required_hi = required[split][region]
                result[split][region] = {
                    "required_gev": required_value,
                    "required_ci": [required_lo, required_hi],
                    "delivered_gev": delivered,
                    "delivered_ci": [delivered_lo, delivered_hi],
                    "ratio": delivered / required_value,
                    "ratio_ci": [delivered_lo / required_value, delivered_hi / required_value],
                }'''
new = '''                per_event_var = matrix.var(axis=1, ddof=1)
                delivered, delivered_lo, delivered_hi = bootstrap_rms(per_event_var, rng)
                # selection-matched delivered statistic: only draws whose mass is inside the
                # same window as the data x sample (the observable population)
                low, high = WINDOW[region]
                windowed_var = []
                for row in matrix:
                    inside = row[(row >= low) & (row <= high)]
                    if len(inside) >= 4:
                        windowed_var.append(float(np.var(inside, ddof=1)))
                windowed_var = np.asarray(windowed_var)
                if len(windowed_var) > 100:
                    delivered_w, delivered_w_lo, delivered_w_hi = bootstrap_rms(windowed_var, rng)
                    selection_fraction = float(len(windowed_var) / len(matrix))
                else:
                    delivered_w, delivered_w_lo, delivered_w_hi = delivered, delivered_lo, delivered_hi
                    selection_fraction = 1.0
                required_value, required_lo, required_hi = required[split][region]
                result[split][region] = {
                    "required_gev": required_value,
                    "required_ci": [required_lo, required_hi],
                    "delivered_gev": delivered,
                    "delivered_ci": [delivered_lo, delivered_hi],
                    "ratio": delivered / required_value,
                    "ratio_ci": [delivered_lo / required_value, delivered_hi / required_value],
                    "delivered_windowed_gev": delivered_w,
                    "delivered_windowed_ci": [delivered_w_lo, delivered_w_hi],
                    "ratio_windowed": delivered_w / required_value,
                    "ratio_windowed_ci": [delivered_w_lo / required_value,
                                          delivered_w_hi / required_value],
                    "selection_fraction": selection_fraction,
                }'''
assert old in t
t = t.replace(old, new, 1)

# 2) amplitude scale from selection-matched delivered
old = '''    raw = canonical_readout(best["params"], draws=32)
    scale = 0.5 * (raw["val"]["jpsi"]["required_gev"] / raw["val"]["jpsi"]["delivered_gev"]
                   + raw["val"]["z"]["required_gev"] / raw["val"]["z"]["delivered_gev"])
    scaled = deepcopy(best["params"])
    scaled["offset"] = [value * scale for value in scaled["offset"]]
    scaled["slope"] = [value * scale for value in scaled["slope"]]
    assessment = canonical_readout(scaled, draws=32)'''
new = '''    raw = canonical_readout(best["params"], draws=32)
    # canonical ensemble amendment (selection-matched): the delivered statistic is evaluated on
    # the draws that pass the same mass-window selection as the data. The unwindowed amplitude is
    # kept as the pre-amendment comparison.
    scale = 0.5 * (
        raw["val"]["jpsi"]["required_gev"] / raw["val"]["jpsi"]["delivered_windowed_gev"]
        + raw["val"]["z"]["required_gev"] / raw["val"]["z"]["delivered_windowed_gev"]
    )
    scale_unwindowed = 0.5 * (
        raw["val"]["jpsi"]["required_gev"] / raw["val"]["jpsi"]["delivered_gev"]
        + raw["val"]["z"]["required_gev"] / raw["val"]["z"]["delivered_gev"]
    )
    scaled = deepcopy(best["params"])
    scaled["offset"] = [value * scale for value in scaled["offset"]]
    scaled["slope"] = [value * scale for value in scaled["slope"]]
    assessment = canonical_readout(scaled, draws=32)'''
assert old in t
t = t.replace(old, new, 1)

# 3) sensitivity amplitude + test use windowed delivered
old = '''        raw_variant = canonical_readout(params, draws=8)
        scale_variant = 0.5 * (
            raw_variant["val"]["jpsi"]["required_gev"] / raw_variant["val"]["jpsi"]["delivered_gev"]
            + raw_variant["val"]["z"]["required_gev"] / raw_variant["val"]["z"]["delivered_gev"]
        )'''
new = '''        raw_variant = canonical_readout(params, draws=8)
        scale_variant = 0.5 * (
            raw_variant["val"]["jpsi"]["required_gev"]
            / raw_variant["val"]["jpsi"]["delivered_windowed_gev"]
            + raw_variant["val"]["z"]["required_gev"]
            / raw_variant["val"]["z"]["delivered_windowed_gev"]
        )'''
assert old in t
t = t.replace(old, new, 1)

old = '''        patch_model(model, scaled_variant)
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
new = '''        patch_model(model, scaled_variant)
        test = {}
        for region in ("jpsi", "z"):
            matrix, _sigma = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=8, batch_size=8192, device=device, seed=args.seed + 20,
            )
            low, high = WINDOW[region]
            windowed_var = [float(np.var(row[(row >= low) & (row <= high)], ddof=1))
                            for row in matrix
                            if int(np.sum((row >= low) & (row <= high))) >= 4]
            delivered = float(np.sqrt(np.mean(windowed_var))) if len(windowed_var) > 100 else float(
                np.sqrt(np.mean(matrix.var(axis=1, ddof=1))))
            required_value = required["test"][region][0]
            test[region] = {"delivered_gev": delivered, "required_gev": required_value,
                            "ratio": delivered / required_value}'''
assert old in t
t = t.replace(old, new, 1)

# 4) print block and payload additions
old = '''    print(f"amplitude scale (split-1) = {scale:.4f}; split-2 canonical ratios: "
          f"jpsi {assessment['test']['jpsi']['ratio']:.4f}, z {assessment['test']['z']['ratio']:.4f}; "
          f"Upsilon 1S = {upsilon['sigma_over_cms']:.4f}")'''
new = '''    print(f"amplitude scale (split-1, selection-matched) = {scale:.4f} "
          f"(unwindowed comparison {scale_unwindowed:.4f}); split-2 canonical ratios: "
          f"jpsi {assessment['test']['jpsi']['ratio_windowed']:.4f}, "
          f"z {assessment['test']['z']['ratio_windowed']:.4f}; "
          f"Upsilon 1S = {upsilon['sigma_over_cms']:.4f}")'''
assert old in t
t = t.replace(old, new, 1)

old = '''        "corrected_law_scaled": scaled,
        "amplitude_scale_split1": float(scale),'''
new = '''        "corrected_law_scaled": scaled,
        "amplitude_scale_split1": float(scale),
        "amplitude_scale_split1_unwindowed_comparison": float(scale_unwindowed),
        "canonical_ensemble_amendment": "delivered statistic is selection-matched: evaluated on "
                                        "decoded draws inside the same mass window as the data x "
                                        "sample; the unwindowed amplitude is kept for comparison",'''
assert old in t
t = t.replace(old, new, 1)

# 5) results text lines
old = '''        f"* amplitude scale from split-1 canonical RMS: {scale:.4f}",
        f"* split-2 canonical ratios: J/psi {assessment['test']['jpsi']['ratio']:.4f}, "
        f"Z {assessment['test']['z']['ratio']:.4f}",'''
new = '''        f"* amplitude scale from split-1 canonical RMS (selection-matched): {scale:.4f} "
        f"(unwindowed comparison {scale_unwindowed:.4f})",
        f"* split-2 canonical ratios (selection-matched): J/psi "
        f"{assessment['test']['jpsi']['ratio_windowed']:.4f}, "
        f"Z {assessment['test']['z']['ratio_windowed']:.4f}",'''
assert old in t
t = t.replace(old, new, 1)

p.write_text(t, encoding="utf-8")
print("patched part B")
