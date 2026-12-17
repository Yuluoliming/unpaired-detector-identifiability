"""Final K5+K6 runner for T4c.

Checks that all six final K4 merge products and their manifests exist, prints
their manifest metadata, then runs the K6 final production and the K5
cross-check in sequence.  Run with repo/.venv/Scripts/python.exe (the only
interpreter with otus_fastsim installed).
"""
import json
import os
import subprocess
import sys
import time

CODE = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
PY = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\.venv", "Scripts", "python.exe")
sys.path.insert(0, CODE)

import t4c_k6_common as K
import t4c_k6_run as R

K.set_bias_suffix("")


def main():
    print("final inputs:")
    ok = True
    for state in ("jpsi", "psi2s", "ups1s"):
        checks = R.k4_inputs_ready(state)
        for side in ("noFSR", "FSR"):
            c = checks[side]
            print("  %-6s %-5s exists=%s rows=%s batches=%s" % (
                state, side, c["exists"], c.get("n_rows_manifest"),
                c.get("n_batches")))
            if c.get("npz_sha256"):
                print("         sha256=%s" % c["npz_sha256"])
            ok = ok and bool(c["exists"])
    if not ok:
        print("ERROR: final K4 products missing; not running")
        return 1

    t0 = time.time()
    cmd6 = [PY, os.path.join(CODE, "t4c_k6_run.py"), "--mode", "k6",
            "--variant", "final", "--bootstrap", "0"]
    print("\nRUN", " ".join(cmd6))
    subprocess.run(cmd6, cwd=r"C:\Users\AhrixMarin\Desktop\otus_program", check=True)

    cmd5 = [PY, os.path.join(CODE, "t4c_k5_run.py"), "--variant", "final"]
    print("\nRUN", " ".join(cmd5))
    subprocess.run(cmd5, cwd=r"C:\Users\AhrixMarin\Desktop\otus_program", check=True)

    print("\nwall %.1f s" % (time.time() - t0))
    for p in ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K6_fsr_impact_per_cell.json",
              "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json",
              "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/figs/K6_jpsi.png",
              "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/figs/K6_psi2s.png",
              "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/figs/K6_ups1s.png"):
        full = p
        print("%-55s %s" % (p, os.path.getsize(full) if os.path.isfile(full) else "MISSING"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
