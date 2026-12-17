import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/_debug_b0_perm.json",encoding="utf-8"))
imp=d["implementation"]["c4"]
print("null_method",imp["null_method"])
print("dev",imp["prereg_deviation"][:150])
print("zero_rule",imp["zero_reference_rule"][:180])
c4=d["evaluations"]["B"]["evaluation"]["C4"]
print("estimator null",c4["estimator"]["null_method"])
print("cell0 keys",sorted(c4["cells"][0].keys()))
print("cell0",c4["cells"][0]["z"],c4["cells"][0]["mu0"],c4["cells"][0]["s0"])
print("det",d["determinism_check"]["identical"],d["determinism_check"]["n_differences"])
print("impl keys",sorted(d["implementation"].keys()))
