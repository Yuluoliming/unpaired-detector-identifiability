
import json
nb = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\tut_stage\notebooks\tutorial.ipynb", encoding="utf-8"))
print("cells", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if any(k in src for k in ("soft_core", ".sample(", "pair_observables", "rebuild_at_mass")):
        print("=" * 30, "code cell", i)
        print(src)
