# -*- coding: utf-8 -*-
"""Wait until the shared GPU is idle: poll nvidia-smi every 60 s; exit after 3 consecutive readings below 20 %.
Also reports the memory in use (another program keeps memory while idle).  usage: python -B gpu_wait.py [log]"""
import subprocess
import sys
import time

log = open(sys.argv[1], "a", encoding="utf-8") if len(sys.argv) > 1 else sys.stdout
low = 0
while True:
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    try:
        u, mu, mt = (int(v) for v in out.split(","))
    except ValueError:
        u, mu, mt = 100, -1, -1
    low = low + 1 if u < 20 else 0
    print("%s util %d %% mem %d / %d MiB consecutive_low %d" % (time.strftime("%H:%M:%S"), u, mu, mt, low), file=log, flush=True)
    if low >= 3:
        break
    time.sleep(60)
print("%s GPU idle" % time.strftime("%H:%M:%S"), file=log, flush=True)
