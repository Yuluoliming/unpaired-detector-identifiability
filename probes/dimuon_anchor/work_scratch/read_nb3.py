import json, pathlib
p = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\otus\PaperPlots\ppzeePaperPlots.ipynb")
nb = json.loads(p.read_text(encoding="utf-8", errors="replace"))
hits = []
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    src = "".join(c["source"])
    if ("subplots" in src) or ("figsize" in src) or ("errorbar" in src) or ("ratio_" in src):
        hits.append((i, src))
print("candidate cells:", [i for i, _ in hits])
if hits:
    i, src = hits[0]
    print("="*70, f"\n----- cell {i} (len {len(src)}) -----\n")
    print(src[:4000])
