import json, pathlib
for name in ("ppzeePaperPlots.ipynb",):
    p = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\otus\PaperPlots") / name
    nb = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code": continue
        src = "".join(c["source"])
        if "savefig" not in src: continue
        print("="*70); print(f"----- cell {i} -----")
        print(src)
