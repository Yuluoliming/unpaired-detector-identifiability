import json, pathlib
p = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\otus\PaperPlots\ppzeePaperPlots.ipynb")
nb = json.loads(p.read_text(encoding="utf-8", errors="replace"))
for i, c in enumerate(nb["cells"]):
    kind = c["cell_type"]
    src = "".join(c["source"])
    first = src.strip().splitlines()[0][:88] if src.strip() else ""
    keys = [k for k in ("plt.figure","subplots","errorbar","plot(","stairs","hist(","legend","savefig","sns.") if k in src]
    print(f"{i:3d} {kind[:4]:4s} len={len(src):5d} {','.join(keys)[:44]:44s} | {first}")
