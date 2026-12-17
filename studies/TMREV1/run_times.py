import os
import re

out = os.path.dirname(os.path.abspath(__file__))
for line in ["psi2S", "Y1S", "Y2S", "Y3S"]:
    p = os.path.join(out, "log_run_%s.txt" % line)
    raw = open(p, "rb").read()
    enc = None
    txt = None
    for e in ("utf-8-sig", "utf-16"):
        try:
            txt = raw.decode(e)
            enc = e
            break
        except Exception:
            continue
    tot = 0.0
    n = 0
    for l in txt.splitlines():
        m = re.search(r"dt=([0-9.]+)s", l)
        if m:
            tot += float(m.group(1))
            n += 1
    print(line, "parts", n, "sum of per-part dt %.1f s" % tot, "enc", enc)
