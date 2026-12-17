import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
s = s.replace('    suffix = "_nmu2" if use_nmu else ""',
              '    suffix = "_nmu2" if use_nmu else ""\n'
              '    if split != "all":\n'
              '        suffix = f"_{split}"')
# drop the unused outdir lines I added
s = s.replace('    outdir = OUT\n    if split != "all":\n        outdir = OUT.parent / f"{OUT.name}_{split}"\n', '')
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("suffix wired to the split")
for i,l in enumerate(s.splitlines(),1):
    if "suffix =" in l: print(f"  {i}: {l.strip()}")
