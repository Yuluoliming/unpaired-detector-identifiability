# -*- coding: utf-8 -*-
"""Wait until the GPU is free: sample nvidia-smi every 5 s; a window is 60 s (12 samples); exit after 3 consecutive
windows whose mean utilisation is below 20 % (the first waiter sampled once a minute and was fooled by the other
program's 5-10 s bursts).  usage: python gpu_wait2.py <log>"""
import subprocess
import sys
import time

log = open(sys.argv[1], "a", encoding="utf-8")
low = 0
while True:
    u, m = [], []
    for _ in range(12):
        try:
            s = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip().split(",")
            u.append(float(s[0]))
            m.append(float(s[1]))
        except Exception:
            pass
        time.sleep(5)
    mean = sum(u) / max(len(u), 1)
    low = low + 1 if mean < 20.0 else 0
    log.write("%s window mean util %.1f %% max %.0f %% mem max %.0f MiB consecutive_low %d\n" % (time.strftime("%H:%M:%S"), mean, max(u or [0]), max(m or [0]), low))
    log.flush()
    if low >= 3:
        log.write("%s GPU idle\n" % time.strftime("%H:%M:%S"))
        break
