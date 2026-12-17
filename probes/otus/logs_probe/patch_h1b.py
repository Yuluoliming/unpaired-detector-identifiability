from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_task_headroom.py")
t = p.read_text(encoding="utf-8")

old = '''    w1 = float(bc.w1_1d(candidate_mass, truth_mass))
    identity = float(bc.w1_1d(identity_mass, truth_mass))
    floor = float(bc.finite_sample_floor(truth_mass, seed=seed))
    denominator = identity - floor
    gauge = (w1 - floor) / denominator if denominator > 0 else float("nan")
    return {
        "w1_gev": w1,
        "identity_w1_gev": identity,
        "floor_w1_gev": floor,
        "gauge": gauge,
        "gauge_valid": bool(denominator > 0),
        "w1_over_identity": w1 / identity if identity > 0 else float("nan"),
        "headroom_recovered": 1.0 - gauge if np.isfinite(gauge) else float("nan"),
    }'''
new = '''    # The bench truth and reco are PAIRED (reco = truth + detector noise), so the same-event
    # identity W1 is far below the independent-sample floor (jpsi: 14.1 vs 18.1 MeV). The
    # CLAUDE section-4 gauge is therefore not defined here; the like-for-like reference is the
    # same-estimator paired identity W1 (reco vs truth), and the ratio to it is the read.
    w1 = float(bc.w1_1d(candidate_mass, truth_mass))
    identity = float(bc.w1_1d(identity_mass, truth_mass))
    floor = float(bc.finite_sample_floor(truth_mass, seed=seed))
    ratio = w1 / identity if identity > 0 else float("nan")
    return {
        "w1_gev": w1,
        "identity_w1_gev": identity,
        "independent_sample_floor_gev": floor,
        "floor_exceeds_identity": bool(floor > identity),
        "w1_over_paired_identity": ratio,
        "headroom_recovered": 1.0 - ratio if np.isfinite(ratio) else float("nan"),
    }'''
assert old in t
t = t.replace(old, new, 1)

# RL arm uses the same estimator: both density-based W1s; keep raw and ratio
old = '''        denominator = rl_identity - floor
        rl_block = {
            "w1_gev": rl_w1,
            "identity_w1_gev": rl_identity,
            "floor_w1_gev": floor,
            "gauge": (rl_w1 - floor) / denominator if denominator > 0 else float("nan"),
            "gauge_valid": bool(denominator > 0),
            "headroom_recovered": (
                1.0 - (rl_w1 - floor) / denominator if denominator > 0 else float("nan")
            ),'''
new = '''        rl_block = {
            "w1_gev": rl_w1,
            "identity_w1_gev": rl_identity,
            "independent_sample_floor_gev": floor,
            "floor_exceeds_identity": bool(floor > rl_identity),
            "w1_over_paired_identity": rl_w1 / rl_identity if rl_identity > 0 else float("nan"),
            "headroom_recovered": (
                1.0 - rl_w1 / rl_identity if rl_identity > 0 else float("nan")
            ),'''
assert old in t
t = t.replace(old, new, 1)
t = t.replace('f"{block[\'ensemble_point_map\'][\'w1_gev\'] * 1e3:.2f} MeV "',
              'f"{block[\'ensemble_point_map\'][\'w1_gev\'] * 1e3:.2f} MeV "')
t = t.replace('''        markdown.append(
            f"| {sample} | point-map ensemble mass | W1 {block['ensemble_point_map']['w1_gev'] * 1e3:.2f} MeV "
            f"(identity {identity['w1_gev'] * 1e3:.2f}, floor {identity['floor_w1_gev'] * 1e3:.2f}) | "
            f"gauge {block['ensemble_point_map']['gauge']:.3f} | "
            f"{100 * block['ensemble_point_map']['headroom_recovered']:.1f}% |"
        )''',
'''        markdown.append(
            f"| {sample} | point-map ensemble mass | W1 {block['ensemble_point_map']['w1_gev'] * 1e3:.2f} MeV "
            f"(paired identity {identity['w1_gev'] * 1e3:.2f}, independent floor "
            f"{identity['independent_sample_floor_gev'] * 1e3:.2f}) | ratio "
            f"{block['ensemble_point_map']['w1_over_paired_identity']:.3f} | "
            f"{100 * block['ensemble_point_map']['headroom_recovered']:.1f}% |"
        )''')
t = t.replace('''        markdown.append(
            f"| {sample} | posterior-sampling ensemble mass | W1 "
            f"{block['posterior']['ensemble_w1_gev'] * 1e3:.2f} MeV | "
            f"gauge {block['posterior']['ensemble_gauge']:.3f} | "
            f"{100 * block['posterior']['ensemble_headroom_recovered']:.1f}% |"
        )''',
'''        markdown.append(
            f"| {sample} | posterior-sampling ensemble mass | W1 "
            f"{block['posterior']['ensemble_w1_gev'] * 1e3:.2f} MeV | ratio "
            f"{block['posterior']['ensemble_w1_over_identity']:.3f} | "
            f"{100 * block['posterior']['ensemble_headroom_recovered']:.1f}% |"
        )''')
t = t.replace('''            f"| {sample} | distribution-level (RL, replay kernel) | W1 {rl['w1_gev'] * 1e3:.2f} MeV "
            f"(identity {rl['identity_w1_gev'] * 1e3:.2f}, floor {rl['floor_w1_gev'] * 1e3:.2f}) | "
            f"gauge {rl['gauge']:.3f} | {100 * rl['headroom_recovered']:.1f}% |"''',
'''            f"| {sample} | distribution-level (RL, replay kernel) | W1 {rl['w1_gev'] * 1e3:.2f} MeV "
            f"(same-estimator identity {rl['identity_w1_gev'] * 1e3:.2f}, independent floor "
            f"{rl['independent_sample_floor_gev'] * 1e3:.2f}) | ratio "
            f"{rl['w1_over_paired_identity']:.3f} | {100 * rl['headroom_recovered']:.1f}% |"''')
# aggregation keys for posterior ensemble
t = t.replace('''                "ensemble_gauge": mean_of(
                    per_seed["ensemble"], ["posterior_sampling", "gauge"]
                ),
                "ensemble_w1_gev": mean_of(
                    per_seed["ensemble"], ["posterior_sampling", "w1_gev"]
                ),''',
'''                "ensemble_gauge": mean_of(
                    per_seed["ensemble"], ["posterior_sampling", "w1_over_paired_identity"]
                ),
                "ensemble_w1_over_identity": mean_of(
                    per_seed["ensemble"], ["posterior_sampling", "w1_over_paired_identity"]
                ),
                "ensemble_w1_gev": mean_of(
                    per_seed["ensemble"], ["posterior_sampling", "w1_gev"]
                ),''')
t = t.replace('''            "ensemble_point_map": {
                "gauge": mean_of(per_seed["ensemble"], ["point_map", "gauge"]),''',
'''            "ensemble_point_map": {
                "w1_over_paired_identity": mean_of(
                    per_seed["ensemble"], ["point_map", "w1_over_paired_identity"]
                ),
                "gauge": mean_of(per_seed["ensemble"], ["point_map", "w1_over_paired_identity"]),''')
# print line: replace gauge prints
t = t.replace('f"point ensemble gauge {ensemble[\'point_map\'][\'gauge\']:.3f}; "',
              'f"point ensemble/identity {ensemble[\'point_map\'][\'w1_over_paired_identity\']:.3f}; "')
t = t.replace('f"posterior ensemble gauge {ensemble[\'posterior_sampling\'][\'gauge\']:.3f}")',
              'f"posterior ensemble/identity {ensemble[\'posterior_sampling\'][\'w1_over_paired_identity\']:.3f}")')
p.write_text(t, encoding="utf-8")
print("H1 gauge->ratio patched")
