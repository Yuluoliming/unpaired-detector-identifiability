import json, pathlib, re, difflib
d=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s10_diff.json").read_text(encoding="utf-8"))
a=pathlib.Path("paper/main.tex.bak_r3fix2").read_text(encoding="utf-8")
b=pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
pa=[p.strip() for p in re.split(r"\n\s*\n",a) if p.strip()]
pb=[p.strip() for p in re.split(r"\n\s*\n",b) if p.strip()]
for k,o in enumerate(d["ops"]):
    print("=====",k,o["tag"],o["i1"],o["j1"])
    for oi,nj in zip(range(o["i1"],o["i2"]),range(o["j1"],o["j2"])):
        x,y=pa[oi],pb[nj]
        sm=difflib.SequenceMatcher(None,x,y,autojunk=False)
        print("  similarity",round(sm.ratio(),4),"len",len(x),len(y))
        for tag,i1,i2,j1,j2 in sm.get_opcodes():
            if tag=="equal": continue
            print("  ",tag,"OLD>>",repr(x[max(0,i1-70):min(len(x),i2+70)]))
            print("      NEW>>",repr(y[max(0,j1-70):min(len(y),j2+70)]))
