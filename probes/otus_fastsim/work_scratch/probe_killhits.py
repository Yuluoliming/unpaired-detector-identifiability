
import os, glob, re
hits = []
for f in glob.glob("work/*.sh") + glob.glob("work/*.ps1") + glob.glob("work/*.py") + glob.glob("code/*.sh"):
    try:
        t = open(f, encoding="utf-8", errors="replace").read()
    except Exception:
        continue
    for i, line in enumerate(t.splitlines(), 1):
        if "pkill" in line or "kill " in line or "killall" in line:
            hits.append(f"{f}:{i}: {line.strip()}")
print("\n".join(hits) if hits else "no kill commands found")
