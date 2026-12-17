import json
m=json.load(open(r"D:/otus_program_data/otus_fastsim/datasets/_t7a_smoke/12356_W2JetsToLNu/manifest.json"))
print(json.dumps(m["self_checks"],indent=1)[:1800])
print("cols equal:",m["self_checks"].get("columns_equal_12353_v1"))
g=json.load(open(r"D:/otus_program_data/otus_fastsim/datasets/_t7a_smoke/12356_W2JetsToLNu/golden_values.json"))
print("samples:",list(g["r_k"]["samples"].keys()),"n_usedA:",g["r_k"]["samples"]["pass_dxy_all"]["n_used"],"n_usedB:",g["r_k"]["samples"]["pass_dxy_eq_1"]["n_used"])
print("A all:",g["r_k"]["samples"]["pass_dxy_all"]["all"])
print("cells A:",len(g["r_k"]["samples"]["pass_dxy_all"]["cells"]))
