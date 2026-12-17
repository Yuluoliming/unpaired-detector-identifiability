import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
# 1. read event_id inside the with-block
s = s.replace('            nmu = z["nMuon"]',
              '            nmu = z["nMuon"]\n            eid_all = z["event_id"]', 1)
# 2. use the cached array instead of reopening the closed file
s = s.replace('            eid = z["event_id"]\n', '            eid = eid_all\n', 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("event_id cached inside the with-block")
for i,l in enumerate(s.splitlines(),1):
    if "eid" in l: print(f"  {i}: {l.strip()}")
