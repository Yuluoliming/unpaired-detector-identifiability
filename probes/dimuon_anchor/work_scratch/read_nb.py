import json, pathlib, re
for name in ("ppzeePaperPlots.ipynb", "ppttbarPaperPlots.ipynb"):
    p = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\otus\PaperPlots") / name
    nb = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    print("="*70); print(name, "cells:", len(nb["cells"]))
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code": continue
        src = "".join(c["source"])
        if "plt." not in src and "subplots" not in src: continue
        print(f"\n----- cell {i} -----")
        print(src[:2600])
        if len(src) > 2600: print("   ...[truncated]")
