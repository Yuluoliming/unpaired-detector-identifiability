import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
for name in ("jpsi","upsilon1s"):
    s = d["samples"][name]
    print("="*30, name, "identity", round(s["identity_error"],5))
    for arm in s["arms"]:
        a = s["arms"][arm]
        keys = a.get("read1") if isinstance(a,dict) else None
        print("--", arm, "keys:", list(a.keys())[:14] if isinstance(a,dict) else type(a))
    for arm in ("pair_mse","pair_gauss","pair_mse_plain","pair_gauss_shuffled","pair_ridge"):
        b = s["budget"].get(arm, {})
        if b:
            print(f"{arm:22s} curve={[round(v,5) for v in b['mean_error_curve']]} sat1.1x={(b.get('saturation_n_1.1x'), b.get('saturation_n_1.1x_oracle'), b.get('saturation_n_1.1x_identity'))} slope={b.get('loglog_slope_pre_saturation'):.3f} {b.get('loglog_slope_pre_saturation_ci95')}")
    # arms: find the N=all ratio for each arm
    for arm in s["arms"]:
        a = s["arms"][arm]
        for key in ("n_all","ratio","identity_ratio","normalised_error","mean_normalised_error","ratio_to_identity"):
            if key in a:
                print(f"   {arm:22s} {key}={a[key]}")
