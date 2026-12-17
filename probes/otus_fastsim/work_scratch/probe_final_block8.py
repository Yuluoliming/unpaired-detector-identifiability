import json
for s in ("jpsi", "psi2s", "ups1s"):
    m = json.load(open(rf"D:/otus_program_data/otus_fastsim/priors/fsr_v1/{s}_fsr_v1_manifest.json", encoding="utf-8"))
    p = m["production"]
    print(s, p["n_batches"], "ev", p["n_events_total"], "has", p["n_has_state"], "acc", p["n_accepted"],
          "acc/ev %.6f" % p["acceptance_per_event"], "acc/has %.6f" % p["acceptance_per_has_state"], "wall_s_sum", p["wall_s_sum"])
