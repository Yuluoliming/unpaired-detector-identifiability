# -*- coding: utf-8 -*-
"""sha256 of the products: text files (json, md, py, log) after CRLF -> LF; binary files (npz) as they are."""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")
names = sys.argv[1:]
for n in names:
    b = open(os.path.join(HERE, n), "rb").read()
    text = not n.endswith(".npz")
    if text:
        b = b.replace(b"\r\n", b"\n")
    print("%s  %s  %s" % (hashlib.sha256(b).hexdigest(), "LF" if text else "raw", n))
