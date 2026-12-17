import json
import pathlib
import sys

sys.path.insert(0, "code")
from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

s = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
usable = set()
for x in s["regions"]["jpsi"]["slices"]:
    if not x.get("usable"):
        continue
    ce = 0.5 * (x["abseta"][0] + x["abseta"][1])
    cp = 0.5 * (x["apt"][0] + x["apt"][1])
    ie = next(i for i in range(len(ETA_EDGES) - 1) if ETA_EDGES[i] <= ce < ETA_EDGES[i + 1])
    ip = next(i for i in range(len(PT_EDGES) - 1) if PT_EDGES[i] <= cp < PT_EDGES[i + 1])
    usable.add((ie, ip))

eta_lbl = [f"{ETA_EDGES[i]}-{ETA_EDGES[i+1]}" for i in range(4)]
print("J/psi usable anchor cells on the 4 x 5 grid")
print("pT (GeV)      " + "".join(f"eta {e:>9s}   " for e in eta_lbl))
for ip in range(4, -1, -1):
    row = f"{PT_EDGES[ip]:5.1f}-{PT_EDGES[ip+1]:6.1f}  "
    for ie in range(4):
        row += f"     {'x' if (ie, ip) in usable else '.':>4s}      "
    print(row)
print(f"\nusable: {len(usable)} of 20")
