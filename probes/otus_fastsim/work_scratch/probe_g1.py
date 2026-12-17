import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G1_settings_test.json"))
for k in ("qed_off", "qed_on"):
    run = d["control_test"]["runs"][k]
    print(k, json.dumps(run)[:900])
    print()
print("control_test.scalars:", {k: v for k, v in d["control_test"].items() if k != "runs"})
