import json
from pathlib import Path
for tag, p in (("filtered", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/structured_width_ladder/results.json"),
               ("prior", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/structured_width_ladder_prior/results.json")):
    d = json.loads(Path(p).read_text())
    print("="*18, tag)
    print("required:", {r: {k: round(v*1e3,3) for k,v in d["required_widths"][r].items()} for r in d["required_widths"]})
    for region in ("jpsi","z"):
        print(region)
        for row in d["rows"][region]:
            mean_s = row["scale"]*d["required_widths"][region]["required_std_gev"]/row["within_std_mean_gev"]
            var_s = row["scale"]*d["required_widths"][region]["required_std_gev"]/row["within_std_rms_gev"]
            print(f"  s={row['scale']:.2f} meanstd {row['within_std_mean_gev']*1e3:8.3f} (ratio {row['std_ratio']:.3f}, impl_s {mean_s:.3f})  sqrtvar {row['within_std_rms_gev']*1e3:8.3f} (impl_s {var_s:.3f})  robust {row['within_robust_median_gev']*1e3:8.3f} (impl_s {row['implied_scale_robust']:.3f})")
    print("best single:", json.dumps(d["best_single_scale"]))
    up = d.get("upsilon_1s_held_out") or {}
    print("upsilon: implied", up.get("implied_scale_1S_target"), "at in-domain best:", up.get("one_s_at_in_domain_best_scale"), "inconsistency", up.get("inconsistency_factor_1S_vs_in_domain"))
    print("data-driven:", {r: (round(v["marginal_w1_min_scale"],3), round(v["marginal_ks_min_scale"],3)) for r,v in d["data_driven_scale_from_cms_marginal"].items()})
