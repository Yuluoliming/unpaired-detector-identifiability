import json, pathlib
p = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\otus\PaperPlots\ppzeePaperPlots.ipynb")
nb = json.loads(p.read_text(encoding="utf-8", errors="replace"))
for i in (5, 46, 64, 66, 69, 71, 73):
    c = nb["cells"][i]
    print("="*68, f"\n----- cell {i} -----")
    print("".join(c["source"]))
