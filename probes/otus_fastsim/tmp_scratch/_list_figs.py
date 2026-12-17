# -*- coding: utf-8 -*-
import json, io, os, glob, hashlib
base = r"C:\Users\AhrixMarin\Desktop\otus_program\figures\otus_fastsim\progress_2026-11-07"
chk = json.load(io.open(os.path.join(base, "_check.json"), encoding="utf-8"))
print("check keys", list(chk.keys()), "items", len(chk.get("items", [])), "manual", len(chk.get("manual", [])), "fixed", len(chk.get("fixed", [])))
rows = []
for f in sorted(glob.glob(os.path.join(base, "*.png"))):
    st = os.stat(f)
    rows.append((os.path.basename(f), st.st_size, st.st_mtime))
for n, s, m in rows:
    import datetime
    print("%-52s %9d %s" % (n, s, datetime.datetime.fromtimestamp(m).strftime("%H:%M:%S")))
