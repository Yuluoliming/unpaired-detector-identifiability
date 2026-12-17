# -*- coding: utf-8 -*-
"""sha256 of every input file of the kit (probe; CPU).  Run by the coordinator after dump_kit.py.

Writes task_book/TMREV1_payload/inputs_sha256.json (full kit) and inputs_sha256_SMOKE.json (smoke kit):
relative path (below the folder 'inputs') -> sha256.  Default kit root D:/otus_program_data/tmrev_kit.
usage: make_hashes.py [--root D:/otus_program_data/tmrev_kit]
"""
import argparse
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAYLOAD = os.path.join(os.path.dirname(os.path.dirname(HERE)), "task_book", "TMREV1_payload")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def walk(base):
    out = {}
    for d, _, files in os.walk(base):
        for fn in sorted(files):
            p = os.path.join(d, fn)
            out[os.path.relpath(p, base).replace("\\", "/")] = sha(p)
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/otus_program_data/tmrev_kit")
    a = ap.parse_args()
    os.makedirs(PAYLOAD, exist_ok=True)
    for sub, name in (("inputs", "inputs_sha256.json"), ("smoke/inputs", "inputs_sha256_SMOKE.json")):
        base = os.path.join(a.root, sub)
        if not os.path.isdir(base):
            print("missing", base)
            continue
        d = walk(base)
        json.dump({"root": base.replace("\\", "/"), "files": d}, open(os.path.join(PAYLOAD, name), "w", encoding="utf-8"), indent=1)
        print("%s: %d files -> %s" % (sub, len(d), os.path.join(PAYLOAD, name)))


if __name__ == "__main__":
    main()
