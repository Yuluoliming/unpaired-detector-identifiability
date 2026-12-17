# -*- coding: utf-8 -*-
"""FGDATA1-REV1, step S9a (GPU): templates of the held-out lines (Y1S, Y2S, Y3S, psi2S) for every field vector.
Per key of the fields file and per line one subprocess runs s9_gi_one.py (interp/gi_model.py unchanged, outputs in
templates/).  The model variant read by G4 is N (fields, direction term 'all', pass weights).
usage: python -B s9_templates.py <fields npz> <tag prefix> [smoke] [keys...]
   e.g. python -B s9_templates.py S9_fields.npz rev            (central and the 20 draws)
        python -B s9_templates.py <gt_fields.npz> ka8 real main_n2p0   (KA8: the stored 12-09 fields)"""
import os
import subprocess
import sys
import time

import numpy as np

import gpu_idle as GI

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.dirname(os.path.dirname(HERE)), ".venv", "Scripts", "python.exe")
LINES = ("Y1S", "Y2S", "Y3S", "psi2S")


def main():
    fields, prefix = os.path.abspath(sys.argv[1]), sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else "real"
    keys = sys.argv[4:] or list(np.load(fields).files)
    logs = os.path.join(HERE, "templates", "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = time.time()
    for k in keys:
        for line in LINES:
            tag = "_%s_%s" % (prefix, k)
            target = os.path.join(HERE, "templates", "gi_%s%s%s.npz" % (line, tag, "_smoke" if mode == "smoke" else ""))
            if os.path.exists(target):
                continue
            if os.environ.get("REV_CPU") != "1":               # GPU: look again before every template (coordinator, 2026-12-14)
                with open(os.path.join(logs, "gpu_checks.log"), "a", encoding="utf-8") as gl:
                    gl.write("%s before %s %s\n" % (time.strftime("%H:%M:%S"), k, line))
                    if not GI.quick_ok(gl):
                        GI.wait_idle(gl)
            env = dict(os.environ, GI_LINE=line, GI_MODE=mode, GI_TAG=tag, GI_FIELDS=fields, GI_KEY=k, PYTHONIOENCODING="utf-8")
            with open(os.path.join(logs, "gi_%s_%s_%s_%s.log" % (prefix, k, line, mode)), "w", encoding="utf-8") as f:
                r = subprocess.run([PY, "-B", os.path.join(HERE, "s9_gi_one.py")], env=env, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
            if r.returncode != 0 or not os.path.exists(target):
                raise SystemExit("FAILED key %s line %s (see templates/logs)" % (k, line))
            print("%s %s %s done (%.0f s)" % (time.strftime("%H:%M:%S"), k, line, time.time() - t0), flush=True)
    print("templates finished (%.0f s)" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
