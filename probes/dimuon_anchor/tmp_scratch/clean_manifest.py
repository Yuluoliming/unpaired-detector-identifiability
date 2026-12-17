import hashlib, os, sys
root = sys.argv[1]
ok = fail = miss = 0
for line in open(os.path.join(root, "MANIFEST.sha256"), encoding="utf-8", errors="replace"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    h, rel = line.split(None, 1)
    rel = rel.lstrip("*").replace("\\", "/")
    p = os.path.join(root, rel.replace("/", os.sep))
    if not os.path.isfile(p):
        miss += 1
        continue
    hh = hashlib.sha256(open(p, "rb").read()).hexdigest()
    ok += hh == h
    fail += hh != h
print("CLEAN_MANIFEST", ok, fail, miss)
