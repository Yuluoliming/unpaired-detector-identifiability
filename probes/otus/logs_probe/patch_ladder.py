from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_width_ladder.py")
t = p.read_text(encoding="utf-8")

# 1) marginal-distance helpers before main()
anchor = "def main() -> int:"
helpers = '''
def w1_and_ks(sample_a: np.ndarray, sample_b: np.ndarray) -> dict[str, float]:
    """W1 (CDF integral) and K-S distance between two one-dimensional samples."""
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return {"w1_gev": float("nan"), "ks": float("nan")}
    pooled = np.concatenate([a, b])
    edges = np.linspace(np.min(pooled), np.max(pooled), 401)
    count_a, _ = np.histogram(a, bins=edges)
    count_b, _ = np.histogram(b, bins=edges)
    cdf_a = np.cumsum(count_a) / max(count_a.sum(), 1)
    cdf_b = np.cumsum(count_b) / max(count_b.sum(), 1)
    width = np.diff(edges)
    return {
        "w1_gev": float(np.sum(np.abs(cdf_a - cdf_b) * width)),
        "ks": float(np.max(np.abs(cdf_a - cdf_b))),
    }


def split_half_floor(sample: np.ndarray, seed: int = 20261001) -> dict[str, float]:
    values = np.asarray(sample, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(values))
    half = len(values) // 2
    return w1_and_ks(values[order[:half]], values[order[half: 2 * half]])


def parabolic_minimum(xs: np.ndarray, ys: np.ndarray) -> float:
    """Minimum of the sampled curve, refined with a parabola through three points."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    index = int(np.argmin(ys))
    if index == 0 or index == len(xs) - 1:
        return float(xs[index])
    x0, x1, x2 = xs[index - 1], xs[index], xs[index + 1]
    y0, y1, y2 = ys[index - 1], ys[index], ys[index + 1]
    denominator = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
    if abs(denominator) < 1e-15:
        return float(x1)
    offset = 0.5 * ((x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)) / denominator
    return float(x1 + offset)


'''
assert helpers not in t
t = t.replace(anchor, helpers + anchor, 1)

# 2) always load arrays for the CMS x marginal; keep z source choice
old = """    resolved = resolve_joint_config(config)
    arrays = None
    if args.z_source == "filtered":
        arrays, _cache_info, _region_configs, _pairs = load_joint_regions(
            resolved, num_samples=None, use_cache=True, log=lambda message: None
        )
    ensembles, ensemble_provenance = load_z_ensemble(args, resolved, arrays)"""
new = """    resolved = resolve_joint_config(config)
    arrays, _cache_info, _region_configs, _pairs = load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    ensembles, ensemble_provenance = load_z_ensemble(args, resolved, arrays)
    cms_masses: dict[str, np.ndarray] = {}
    identity: dict[str, dict[str, float]] = {}
    for region in REGIONS:
        x = np.asarray(arrays[region]["x_test"], dtype=np.float64)
        if len(x) > args.marginal_events:
            x = x[np.random.default_rng(args.seed + 7).choice(len(x), args.marginal_events, replace=False)]
        cms_masses[region] = mass8(x)
        identity[region] = w1_and_ks(mass8(np.asarray(ensembles[region])), cms_masses[region])
    print("[identity] raw z vs CMS x mass W1/KS: "
          + ", ".join(f"{region} {identity[region]['w1_gev'] * 1e3:.3f} MeV / {identity[region]['ks']:.3f}"
                      for region in REGIONS))"""
assert old in t
t = t.replace(old, new, 1)

# 3) per-scale marginal scan
old = """            rows[region].append(record)
            print("""
new = """            decoded_masses = matrix.ravel()
            marginal = w1_and_ks(decoded_masses, cms_masses[region])
            record["marginal_w1_gev"] = marginal["w1_gev"]
            record["marginal_ks"] = marginal["ks"]
            rows[region].append(record)
            print("""
assert old in t
t = t.replace(old, new, 1)

# 4) after loop: data-driven scale estimates
old = """    summary = {}
    for region in REGIONS:"""
new = """    data_driven: dict[str, dict] = {}
    for region in REGIONS:
        scale_values = np.asarray([row["scale"] for row in rows[region]])
        w1_values = np.asarray([row["marginal_w1_gev"] for row in rows[region]])
        ks_values = np.asarray([row["marginal_ks"] for row in rows[region]])
        data_driven[region] = {
            "marginal_w1_min_scale": parabolic_minimum(scale_values, w1_values),
            "marginal_ks_min_scale": parabolic_minimum(scale_values, ks_values),
            "w1_at_scales_gev": {
                f"{row['scale']:.3f}": row["marginal_w1_gev"] for row in rows[region]
            },
            "ks_at_scales": {f"{row['scale']:.3f}": row["marginal_ks"] for row in rows[region]},
            "cms_x_split_half_floor": split_half_floor(cms_masses[region]),
            "identity_z_vs_cms_x": identity[region],
        }
    summary = {}
    for region in REGIONS:"""
assert old in t
t = t.replace(old, new, 1)

# 5) payload additions
old = """        "implied_scale": {"std_convention": implied_std, "robust_convention": implied_robust},"""
new = """        "implied_scale": {"std_convention": implied_std, "robust_convention": implied_robust},
        "data_driven_scale_from_cms_marginal": data_driven,"""
assert old in t
t = t.replace(old, new, 1)

# 6) print data-driven estimates
old = """    print(f"  best single scale: std {payload['best_single_scale']['std_convention']['scale']:.4f} \""""
new = """    for region in REGIONS:
        print(f"  data-driven scale from CMS marginal, {region}: "
              f"W1-min {data_driven[region]['marginal_w1_min_scale']:.4f}  "
              f"KS-min {data_driven[region]['marginal_ks_min_scale']:.4f}  "
              f"(identity W1 {identity[region]['w1_gev'] * 1e3:.2f} MeV, "
              f"split-half floor {data_driven[region]['cms_x_split_half_floor']['w1_gev'] * 1e3:.2f} MeV)")
    print(f"  best single scale: std {payload['best_single_scale']['std_convention']['scale']:.4f} \""""
assert old in t
t = t.replace(old, new, 1)

# 7) new argument
old = """    parser.add_argument("--draws", type=int, default=32)"""
new = """    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--marginal-events", type=int, default=100000,
                        help="cap on CMS x_test events used in the marginal W1/KS scan")"""
assert old in t
t = t.replace(old, new, 1)

# 8) markdown section
old = """    markdown += [
        "## Read","""
new = """    markdown += [
        "## Data-driven scale from the CMS marginal",
        "",
        "The CMS x_test mass marginal is the only data-side handle on the width (no truth partner).",
        "For each scale the decoded marginal D(z) is compared with it by W1 and K-S; the minimum",
        "over the scan is a data-driven estimate of the scale.",
        "",
        "| region | W1-min scale | KS-min scale | identity W1 [MeV] | CMS split-half floor W1 [MeV] |",
        "|---|---|---|---|---|",
    ]
    for region in REGIONS:
        block = data_driven[region]
        markdown.append(
            f"| {region} | {block['marginal_w1_min_scale']:.4f} | {block['marginal_ks_min_scale']:.4f} | "
            f"{identity[region]['w1_gev'] * 1e3:.3f} | {block['cms_x_split_half_floor']['w1_gev'] * 1e3:.3f} |"
        )
    markdown += [
        "",
        "## Read","""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("ladder extended with marginal data-driven scan")
