import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
for name in ("jpsi","upsilon1s"):
    s = d["samples"][name]
    print("="*25, name, "identity", round(s["identity_error"],5))
    for arm in ("pair_mse","pair_gauss","pair_mse_plain","pair_gauss_shuffled","pair_ridge"):
        a = s["arms"].get(arm, {})
        for budget in a:
            if budget in ("6112","6998","all"):
                blk = a[budget]
                print(f"  {arm:20s} N={budget}: mean_error={blk.get('mean_error'):.5f} ratio={blk.get('ratio_to_identity_mean'):.5f} std={blk.get('std_error')}")
    cal = s.get("calibration", {}).get("pair_gauss", {})
    for budget in cal:
        print("  calib", budget, cal[budget].get("mean_over_seeds"), cal[budget].get("bands_on_mean"))
