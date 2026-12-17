from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_finalize.py")
t = p.read_text(encoding="utf-8")
old = '''        cell["mask"] = ((pair_eta >= cell["eta_low"]) & (pair_eta < cell["eta_high"])
                        & (pair_pt >= cell["pt_low"]) & (pair_pt < cell["pt_high"]))'''
new = '''        cell["mask"] = ((pair_eta >= cell["eta_low"]) & (pair_eta < cell["eta_high"])
                        & (pair_pt >= cell["pt_low"]) & (pair_pt < cell["pt_high"]))
        cell["eta_mu"] = eta_m[cell["mask"]]
        cell["pt_mu"] = pt_m[cell["mask"]]'''
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("patched finalize cell kinematics")
