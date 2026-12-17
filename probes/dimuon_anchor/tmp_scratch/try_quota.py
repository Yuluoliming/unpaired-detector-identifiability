import os, sys
from pathlib import Path
sys.path.insert(0, str(Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/scripts").resolve()))
import make_fixture as mf

orig = mf.targets_for

def patched(args):
    t = orig(args)
    extra = os.environ.get("EXTRA_JPSI_CELLS", "")
    for item in extra.split(";"):
        item = item.strip()
        if not item:
            continue
        cell, val = item.split("=")
        ie, ip = cell.split(",")
        t["jpsi"][int(ie), int(ip)] = int(val)
    return t

mf.targets_for = patched
argv = ["--source", os.environ["SRC"], "--out", os.environ["OUT"], "--seed", "20261105",
        "--n-psi2s-cell", os.environ.get("PSI", "6000"),
        "--n-ups1s-cell", os.environ.get("UPS", "6000")]
raise SystemExit(mf.main(argv))
