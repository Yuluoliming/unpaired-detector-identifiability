# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
d = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify")/"T8a-r"/"V2_alpha_n.json").read_text(encoding="utf-8"))
for st in ("jpsi","psi2s"):
    stb = d["data_tables"][st]["stability"]
    dm = [-v["d_mu_MeV"] for v in stb.values()]
    ds = [v["d_sigma_MeV"] for v in stb.values()]
    print(st, "n", len(stb), "d_mu MeV range %.3f .. %.3f" % (min(dm), max(dm)),
          "d_sigma MeV range %.3f .. %.3f" % (min(ds), max(ds)))
    print("  d_mu>1MeV cells", [k for k,v in stb.items() if abs(v["d_mu_MeV"])>1.0])
    print("  d_sigma>1MeV cells", [k for k,v in stb.items() if abs(v["d_sigma_MeV"])>1.0])
    t = d["data_tables"][st]
    chi = {c: e["nominal"]["chi2_ndf"] for c,e in t["cells"].items() if e.get("nominal")}
    print("  chi2/ndf max %.2f at %s; >2 cells %s" % (max(chi.values()), max(chi,key=chi.get), [c for c,v in chi.items() if v>2]))
