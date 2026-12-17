import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
import measure_anchor as ma

fx = Path(sys.argv[1]).resolve()
out = fx.parent / "anchor_check"
ma.DSET = fx
ma.HIST_OUT = out / "hists"
ma.RES_OUT = out / "anchoring"
ma.REGIONS = {k: ma.REGIONS[k] for k in ("jpsi", "psi2s", "ups1s")}
sys.argv = ["measure_anchor.py"]
rc = ma.main()
print("rc", rc)
