# -*- coding: utf-8 -*-
"""Dispatch guard of TMREV1 (DeepSeek) and TMREV2 (Sonnet).  Run by Fable from the project root before dispatch.

1. LF-normalised sha256 of the three payload files.
2. Every input file of the full kit and of the smoke kit against the two lists of the payload (binary sha256).
3. The placeholders of the two task books are filled with these values (first run); on a later run the values
   already written there must equal the computed ones.
4. studies/TMREV1 and studies/TMREV2 must not exist.
5. Snapshots: git status, listing of the inputs, listing of studies/.
Exit code 0 only if everything holds.  One line is appended to dispatch.log.
"""
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(ROOT, "task_book", "TMREV1_dispatch")
PAY = os.path.join(ROOT, "task_book", "TMREV1_payload")
BOOKS = ("OTUS_PROJECT_TMREV1_SECOND_IMPLEMENTATION_OF_THE_TEMPLATE_CHAIN_FOR_DEEPSEEK_2026-12-09.md",
         "OTUS_PROJECT_TMREV2_SECOND_IMPLEMENTATION_OF_THE_TEMPLATE_CHAIN_FOR_SONNET_2026-12-09.md")
KIT = "D:/otus_program_data/tmrev_kit"


def sha_lf(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def sha_bin(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def check_list(name, base):
    L = json.load(open(os.path.join(PAY, name), encoding="utf-8"))["files"]
    bad, size, lines = [], 0, []
    for rel, want in L.items():
        p = os.path.join(base, rel)
        if not os.path.exists(p):
            bad.append(rel + " (missing)")
            continue
        size += os.path.getsize(p)
        lines.append("%12d  %s" % (os.path.getsize(p), rel))
        if sha_bin(p) != want:
            bad.append(rel)
    on_disk = sum(len(f) for _, _, f in os.walk(base))
    if on_disk != len(L):
        bad.append("files on disk %d, in the list %d" % (on_disk, len(L)))
    return len(L), size, bad, lines


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ok = True
    hs = {n: sha_lf(os.path.join(PAY, n)) for n in ("SPEC.md", "inputs_sha256.json", "inputs_sha256_SMOKE.json")}
    nf, sf, badf, linesf = check_list("inputs_sha256.json", KIT + "/inputs")
    ns, ss, bads, liness = check_list("inputs_sha256_SMOKE.json", KIT + "/smoke/inputs")
    print("payload:", json.dumps(hs, indent=1))
    print("full kit: %d files, %.2f GB, mismatches %s" % (nf, sf / 1e9, badf))
    print("smoke kit: %d files, %.2f GB, mismatches %s" % (ns, ss / 1e9, bads))
    ok = ok and not badf and not bads
    fill = {"@@SPEC@@": "`%s`" % hs["SPEC.md"], "@@FULL@@": "`%s`" % hs["inputs_sha256.json"], "@@SMOKE@@": "`%s`" % hs["inputs_sha256_SMOKE.json"],
            "@@NFULL@@": str(nf), "@@GBFULL@@": "%.2f" % (sf / 1e9), "@@NSMOKE@@": str(ns), "@@GBSMOKE@@": "%.2f" % (ss / 1e9)}
    for b in BOOKS:
        p = os.path.join(ROOT, "task_book", b)
        t = io.open(p, encoding="utf-8", newline="").read()
        if "@@" in t:
            for k, v in fill.items():
                t = t.replace(k, v)
            assert "@@" not in t, "a placeholder is left in " + b
            io.open(p, "w", encoding="utf-8", newline="").write(t)
            print("filled the placeholders of", b)
        for n in hs:
            if hs[n] not in t:
                print("MISMATCH: the hash of %s is not in %s" % (n, b))
                ok = False
    absent = [not os.path.exists(os.path.join(ROOT, "studies", s)) for s in ("TMREV1", "TMREV2")]
    print("studies/TMREV1 absent: %s ; studies/TMREV2 absent: %s" % tuple(absent))
    ok = ok and all(absent)
    st = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    io.open(os.path.join(HERE, "git_status_before.txt"), "w", encoding="utf-8", newline="\n").write(st)
    io.open(os.path.join(HERE, "listing_inputs_before.txt"), "w", encoding="utf-8", newline="\n").write(
        "full\n" + "\n".join(linesf) + "\nsmoke\n" + "\n".join(liness) + "\n")
    io.open(os.path.join(HERE, "listing_studies_before.txt"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(sorted(os.listdir(os.path.join(ROOT, "studies")))) + "\n")
    line = "%s guard: payload 3 of 3 hashes computed (LF-normalised; SPEC %s); inputs %d + %d files, %d mismatches; studies/TMREV1 and studies/TMREV2 absent: %s; snapshots written; %s" % (
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), hs["SPEC.md"][:12], nf, ns, len(badf) + len(bads), all(absent), "OK" if ok else "NOT OK")
    io.open(os.path.join(HERE, "dispatch.log"), "a", encoding="utf-8", newline="\n").write(line + "\n")
    print(line)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
