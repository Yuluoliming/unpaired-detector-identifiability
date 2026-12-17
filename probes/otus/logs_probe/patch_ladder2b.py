from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_width_ladder.py")
t = p.read_text(encoding="utf-8")

# run upsilon phase inside the scale loop, after the region loop
old = """            print(
                f"  s={scale:.3f} {region:>5s}: std {stats['within_std_mean_gev'] * 1e3:8.3f} MeV "
                f"(x{record['std_ratio']:.3f}) robust {stats['within_robust_median_gev'] * 1e3:8.3f} MeV "
                f"(x{record['robust_ratio']:.3f}) implied s(std)={record['implied_scale_std']:.3f} "
                f"implied s(robust)={record['implied_scale_robust']:.3f}"
            )"""
new = """            print(
                f"  s={scale:.3f} {region:>5s}: std {stats['within_std_mean_gev'] * 1e3:8.3f} MeV "
                f"(x{record['std_ratio']:.3f}) robust {stats['within_robust_median_gev'] * 1e3:8.3f} MeV "
                f"(x{record['robust_ratio']:.3f}) implied s(std)={record['implied_scale_std']:.3f} "
                f"implied s(robust)={record['implied_scale_robust']:.3f}"
            )
        if not args.skip_upsilon:
            upsilon = upsilon_1s_readout(
                model,
                args.upsilon_prior,
                device,
                events=args.upsilon_events,
                seed=args.seed,
            )
            upsilon_rows.append({"scale": float(scale), **upsilon})
            print(
                f"  s={scale:.3f} upsilon1s: 1S sigma {upsilon['sigma_mev']:.2f} MeV = "
                f"{upsilon['sigma_over_cms']:.3f} x CMS"
            )"""
assert old in t
t = t.replace(old, new, 1)

# initialize upsilon_rows before scale loop
old = "    rows: dict[str, list[dict]] = {region: [] for region in REGIONS}"
new = "    rows: dict[str, list[dict]] = {region: [] for region in REGIONS}\n    upsilon_rows: list[dict] = []"
assert old in t
t = t.replace(old, new, 1)

# after data_driven block: compute upsilon-derived quantities
old = """    summary = {}
    for region in REGIONS:"""
new = """    upsilon_summary = {}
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
    summary = {}
    for region in REGIONS:"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("part2 ok")
