import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/results.json", encoding="utf-8"))
h = d["headline"]
for bs in h["blind_spots"]:
    print("== index", bs.get("index"), "|", bs.get("metric_family")[:60])
    print("   keys:", list(bs.keys()))
    print("   effect_sigma:", bs.get("effect_sigma"), "by_sample:", bs.get("effect_sigma_by_sample"))
    for k in bs:
        if "contrast" in k or "detect" in k or "paired" in k:
            print("   ", k, "=", json.dumps(bs[k])[:400])
print("\nconditional_panel:", json.dumps(h["conditional_panel_width_sensitivity"], indent=1)[:800])
print("\nencoder_monotonicity:", json.dumps(h["encoder_width_monotonicity"], indent=1)[:600])
