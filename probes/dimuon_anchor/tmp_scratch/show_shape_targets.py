import sys
from pathlib import Path
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code") / "ml"))
from ml.shape_objective import load_shape_targets
t = load_shape_targets()
print("n targets:", len(t))
for k, v in t.items():
    print(k, "n=%d" % v["n"], "sigma=%.4f" % v["sigma"], "mu=%.4f" % v["mu"], "fracs=" + " ".join("%.3f" % x for x in v["fracs"]))
