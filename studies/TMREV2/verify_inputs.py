import hashlib, json, sys, os
sys.stdout.reconfigure(encoding="utf-8")
LIST = sys.argv[1]
d = json.load(open(LIST))
root = d["root"]
bad = 0
for name, h in d["files"].items():
    p = os.path.join(root, name)
    s = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            s.update(blk)
    if s.hexdigest() != h:
        bad += 1
        print("MISMATCH", name)
print(LIST, "files", len(d["files"]), "mismatches", bad)
