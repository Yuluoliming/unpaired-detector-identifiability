import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_scaling.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
if "sys.path.insert" not in s:
    s = s.replace("import json\nfrom pathlib import Path",
                  "import json\nimport sys\nfrom pathlib import Path", 1)
    s = s.replace('OUT = ROOT / "results" / "ml" / "anchor_scaling.json"',
                  'OUT = ROOT / "results" / "ml" / "anchor_scaling.json"\n'
                  'sys.path.insert(0, str(ROOT / "code"))', 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("sys.path fixed")
