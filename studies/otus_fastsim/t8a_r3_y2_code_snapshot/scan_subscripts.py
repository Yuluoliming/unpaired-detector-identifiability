
import ast, json, os, sys, io

out = []
paths = []
for d in ("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code",):
    for f in sorted(os.listdir(d)):
        if f.startswith("t8a") and f.endswith(".py"):
            paths.append(os.path.join(d, f))
# also repo closure/truth modules
for sub in ("closure","truth"):
    dd = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src","otus_fastsim", sub)
    for f in sorted(os.listdir(dd)):
        if f.endswith(".py"):
            paths.append(os.path.join(dd,f))

for p in paths:
    with open(p, encoding="utf-8") as fh:
        src = fh.read()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        out.append({"file": os.path.relpath(p, r"C:\Users\AhrixMarin\Desktop\otus_program"), "error": str(e)})
        continue
    rows = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            try:
                idx = ast.get_source_segment(src, node.slice) or ""
            except Exception:
                idx = "?"
            base = ast.get_source_segment(src, node.value) or ""
            rows.append({"line": node.lineno, "base": base, "idx": idx})
    out.append({"file": os.path.relpath(p, r"C:\Users\AhrixMarin\Desktop\otus_program"), "n_subscript": len(rows), "rows": rows})

with open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_y2_code_snapshot","subscripts.json"),"w",encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("files", len(out))
print("total subs", sum(o.get("n_subscript",0) for o in out))
