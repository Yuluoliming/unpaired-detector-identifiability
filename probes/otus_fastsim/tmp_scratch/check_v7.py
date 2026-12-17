"""Lead-side independent check of the V7 derived dataset (read-only)."""
import hashlib
import json
import os

import numpy as np

D = os.path.join("work", "datasets", "sim12353_muons_v0")
man = json.load(open(os.path.join(D, "manifest.json"), encoding="utf-8"))
gold = json.load(open(os.path.join(D, "golden_values.json"), encoding="utf-8"))

print("n_rows manifest:", man["n_rows"], "shards:", man["n_shards"])
print("total_size_bytes:", man["total_size_bytes"], "=", round(man["total_size_bytes"] / 2**30, 3), "GiB")

cols = list(man["columns"].keys()) if isinstance(man["columns"], dict) else man["columns"]
rows = {0: 0, 1: 0, 2: 0}
tot = 0
ok = True
for sh in man["shards"]:
    p = os.path.join(D, sh["file"])
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    dg = h.hexdigest()
    if dg != sh["sha256"]:
        ok = False
        print("SHA MISMATCH", sh["file"])
    z = np.load(p, allow_pickle=False)
    n = len(z["split"])
    tot += n
    if n != sh["rows"]:
        ok = False
        print("ROW MISMATCH", sh["file"], n, sh["rows"])
    for k in (0, 1, 2):
        rows[k] += int((z["split"] == k).sum())
    if list(z.keys()) != cols:
        ok = False
        print("COLUMN ORDER MISMATCH", sh["file"], len(z.keys()), len(cols))
    z.close()

print("sha256+rows+cols all match:", ok)
print("total rows:", tot)
print("split counts:", rows, "golden:", gold["n_rows"])
