
import ast, json, os

targets = []
for d in ("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code",):
    for f in sorted(os.listdir(d)):
        if f.startswith("t8a") and f.endswith(".py"):
            targets.append(os.path.join(d, f))
for sub in ("closure","truth"):
    dd = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src","otus_fastsim", sub)
    for f in sorted(os.listdir(dd)):
        if f.endswith(".py"):
            targets.append(os.path.join(dd,f))

KEY = {"sl","mask","keep","good","sel","idx","ev","ev_s","t","take","perm","order",
       "chunk","bins","bidx","imask","inwin","acc","ok","in_peak","in_sb","selected",
       "evt","event","event_id","event_key","key","keys","permutation","shuffle",
       "keep_mask","sel_idx","sub","index","indices","arg","args","i"}

def idx_names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
    return out

rows = []
for p in targets:
    src = open(p, encoding="utf-8").read()
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        seg = ast.get_source_segment(src, node.slice) or ""
        names = idx_names(node.slice)
        # interesting if index contains a name in KEY or an attribute chain / call on such
        interesting = bool(names & KEY) or "event_index" in seg or "truth_index" in seg or "searchsorted" in seg or "take" in seg
        if not interesting:
            continue
        base = ast.get_source_segment(src, node.value) or ""
        rows.append({"file": os.path.relpath(p, r"C:\Users\AhrixMarin\Desktop\otus_program"), "line": node.lineno,
                     "base": base, "idx": seg, "stmt": lines[node.lineno-1].strip()[:200]})

with open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_y2_code_snapshot","candidates.json"),"w",encoding="utf-8") as fh:
    json.dump(rows, fh, indent=1)
from collections import Counter
c = Counter(r["file"] for r in rows)
for f,n in sorted(c.items(), key=lambda kv:-kv[1]):
    print(n, f)
print("total", len(rows))
