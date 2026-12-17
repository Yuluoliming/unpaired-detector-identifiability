import json, difflib, pathlib, re
a = pathlib.Path("paper/main.tex.bak_r3fix2").read_text(encoding="utf-8")
b = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
def paras(s):
    return [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
pa, pb = paras(a), paras(b)
sm = difflib.SequenceMatcher(None, pa, pb, autojunk=False)
ops = []
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal": continue
    ops.append({"tag": tag, "i1": i1, "i2": i2, "j1": j1, "j2": j2,
                "n_old": i2-i1, "n_new": j2-j1,
                "old": [x[:160] for x in pa[i1:i2]],
                "new": [x[:160] for x in pb[j1:j2]]})
out = {"n_paras_old": len(pa), "n_paras_new": len(pb), "n_ops": len(ops),
       "n_replace": sum(1 for o in ops if o["tag"]=="replace"),
       "n_insert": sum(1 for o in ops if o["tag"]=="insert"),
       "n_delete": sum(1 for o in ops if o["tag"]=="delete"), "ops": ops}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s10_diff.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k:out[k] for k in ("n_paras_old","n_paras_new","n_ops","n_replace","n_insert","n_delete")}, ensure_ascii=False))
for k,o in enumerate(ops):
    print("---", k, o["tag"], "old", o["n_old"], "new", o["n_new"])
    for x in o["old"]: print("OLD", x.replace("\n"," "))
    for x in o["new"]: print("NEW", x.replace("\n"," "))
