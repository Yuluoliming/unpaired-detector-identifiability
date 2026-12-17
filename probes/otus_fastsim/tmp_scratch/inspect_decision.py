
import json
obj = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/decision_smoke_out.json", encoding="utf-8"))
print("records:", [(r["name"], r["family"], r["n_crossproc"]) for r in obj["records"]])
print("verdicts:", {k: v["layer1"]["verdict"] for k, v in obj["candidates"].items()})
print("failed:", {k: v["layer1"]["failed_conditions"] for k, v in obj["candidates"].items()})
print("failed checks:", {k: [(c["condition"], c["value"], c.get("threshold"), c["pass"]) for c in v["layer1"]["checks"] if not c["pass"]] for k, v in obj["candidates"].items()})
print("ranking keys:", {f: [(e["rank"], e["name"]) for e in v] for f, v in obj["family_ranking"].items()})
print("selection:", {k: obj["selection"][k] for k in ("k_sim", "other_family", "selected_family", "families_fully_eliminated", "layer1_verdict")})
print("problems:", obj["problems"])
print("layer2 missing:", obj["best_baselines"]["layer2"]["missing_baselines"])
print("C3 best:", json.dumps(obj["best_baselines"]["layer1"]["metrics"]["C3"], ensure_ascii=False)[:300])
print("second_layer:", json.dumps(obj["second_layer"], ensure_ascii=False)[:300])
