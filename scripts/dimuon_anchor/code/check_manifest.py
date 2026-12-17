import hashlib, os
ok = fail = miss = 0
bad = []
for line in open("MANIFEST.sha256", encoding="utf-8", errors="replace"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    h, rel = line.split(None, 1)
    rel = rel.lstrip("*").replace("\\", "/")
    if not os.path.isfile(rel):
        miss += 1
        continue
    d = hashlib.sha256(open(rel, "rb").read()).hexdigest()
    if d == h:
        ok += 1
    else:
        fail += 1
        bad.append(rel)
print("OK", ok, "FAIL", fail, "MISS", miss)
print("\n".join(bad[:30]))
