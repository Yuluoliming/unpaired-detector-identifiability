import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/make_pairs.py")
s = p.read_text(encoding="utf-8")
old = """                        os_mask = q[a] * q[b] < 0
                        a, b = a[os_mask], b[os_mask]"""
new = """                        prod = q[a] * q[b]
                        sign_mask = ((prod < 0) if args.sign == "os"
                                     else (prod > 0))
                        a, b = a[sign_mask], b[sign_mask]"""
assert old in s, "pattern not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("mask patched, syntax OK")
for i,l in enumerate(s.splitlines(),1):
    if "sign_mask" in l or "args.sign" in l: print(f"  {i}: {l.strip()}")
