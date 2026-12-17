import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4\E1_fit_data.json", encoding="utf-8"))
z = d["caveats"]["z"]
print("z:", json.dumps({k: z[k] for k in ("n_pairs_sel","n_events_sel","pairs_per_event_mean","frac_pairs_in_multi_pair_events")}))
print("z nmuon:", json.dumps(z["nmuon"]))
print("validation keys:", list(d["validation_vs_anchor_table"].keys()))
print(json.dumps(d["reference"]["z"], indent=1)[:600])
