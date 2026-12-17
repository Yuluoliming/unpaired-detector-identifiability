from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_width_ladder.py")
t = p.read_text(encoding="utf-8")

# 1) clean the upsilon summary block
old = """    upsilon_summary = {}
    if upsilon_rows:
        upsilon_scales = np.asarray([row["scale"] for row in upsilon_rows])
        upsilon_ratios = np.asarray([row["sigma_over_cms"] for row in upsilon_rows])
        implied_upsilon = float(np.median(upsilon_scales / upsilon_ratios))
        upsilon_summary = {
            "rows": upsilon_rows,
            "implied_scale_1S_target": implied_upsilon,
            "one_s_over_one_at_best_in_domain_scale": (
                float(np.interp(best_scale_std := None or 0.0, [], [])) if False else None
            ),
        }
    summary = {}"""
new = """    upsilon_summary: dict = {}
    if upsilon_rows:
        upsilon_scales = np.asarray([row["scale"] for row in upsilon_rows])
        upsilon_ratios = np.asarray([row["sigma_over_cms"] for row in upsilon_rows])
        implied_upsilon = float(np.median(upsilon_scales / upsilon_ratios))
        ratio_coefficient = float(
            np.dot(upsilon_scales, upsilon_ratios) / np.dot(upsilon_scales, upsilon_scales)
        )
        residual = upsilon_ratios - ratio_coefficient * upsilon_scales
        upsilon_summary = {
            "rows": upsilon_rows,
            "implied_scale_1S_target": implied_upsilon,
            "one_s_over_cms_per_unit_scale": ratio_coefficient,
            "relative_rms_residual": float(
                np.sqrt(np.mean(residual**2)) / np.mean(upsilon_ratios)
            ),
            "cms_1s_sigma_mev": float(component_test.CMS_FIT["1S"]["sigma"] * 1e3),
            "caveat": "Upsilon is a held-out readout here: it is not used in any fit or scan, "
                      "and its value is measured at each scale with the project's 1.69 fitter",
        }
    summary = {}"""
assert old in t
t = t.replace(old, new, 1)

# 2) compute best single scales once, augment upsilon summary
old = """    payload = {"""
new = """    best_single = {
        "std_convention": best_scale(implied_std),
        "robust_convention": best_scale(implied_robust),
    }
    if upsilon_summary:
        best_std_scale = best_single["std_convention"]["scale"]
        upsilon_scales = np.asarray([row["scale"] for row in upsilon_rows])
        upsilon_ratios = np.asarray([row["sigma_over_cms"] for row in upsilon_rows])
        ratios_at_best = float(
            np.interp(best_std_scale, upsilon_scales, upsilon_ratios,
                      left=upsilon_ratios[0], right=upsilon_ratios[-1])
        )
        upsilon_summary["one_s_at_in_domain_best_scale"] = {
            "scale": best_std_scale,
            "one_s_over_cms": ratios_at_best,
        }
        upsilon_summary["inconsistency_factor_1S_vs_in_domain"] = float(
            upsilon_summary["implied_scale_1S_target"] / best_std_scale
        )
        print(f"  upsilon 1S implied scale for 1S/CMS=1: {upsilon_summary['implied_scale_1S_target']:.4f}; "
              f"at the in-domain best scale {best_std_scale:.4f} the 1S reads {ratios_at_best:.3f} x CMS; "
              f"inconsistency factor {upsilon_summary['inconsistency_factor_1S_vs_in_domain']:.3f}x")
    payload = {"""
assert old in t
t = t.replace(old, new, 1)

# 3) payload: use precomputed best_single and add upsilon block
old = """        "best_single_scale": {
            "std_convention": best_scale(implied_std),
            "robust_convention": best_scale(implied_robust),
        },"""
new = """        "best_single_scale": best_single,
        "upsilon_1s_held_out": upsilon_summary,"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("part3 ok")
