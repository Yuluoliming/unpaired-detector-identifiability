import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
z = d["samples"].get("z", {})
print("z identity:", z.get("identity_error"))
for arm in ("pair_mse","pair_gauss","pair_ridge","pair_mse_plain","pair_gauss_shuffled"):
    a = z.get("arms",{}).get(arm,{})
    for budget in a:
        if budget.isdigit() and int(budget) > 5000:
            blk = a[budget]
            print(f"  z {arm:20s} N={budget}: ratio={blk.get('ratio_to_identity_mean'):.4f} err={blk.get('mean_error'):.5f}")
cal = z.get("calibration",{}).get("pair_gauss",{})
for budget in cal:
    if budget.isdigit() and int(budget) > 5000:
        print("  z calib:", cal[budget].get("mean_over_seeds"), cal[budget].get("bands_on_mean"))
b = z.get("budget",{})
for arm in ("pair_gauss","pair_mse"):
    bb=b.get(arm,{})
    print(" z budget", arm, "curve:", [round(v,5) for v in bb.get("mean_error_curve",[])], "sat:", bb.get("saturation_n_1.1x"), "slope:", bb.get("loglog_slope_pre_saturation"))
print("\nzero_pairing:", json.dumps(d.get("zero_pairing"), indent=1)[:1000])
print("\nstatus:", d.get("status"), "unfinished:", d.get("unfinished"), "failures:", d.get("failures"))
