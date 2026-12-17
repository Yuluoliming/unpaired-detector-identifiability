# -*- coding: utf-8 -*-
"""Is the GPU free?  (rule of the GPU rebuild, coordinator 2026-12-14)
  idle = over the last 3 minutes, nvidia-smi utilisation sampled every 5 s has mean < 10 % and max < 50 %, and no
         process with the image name blender.exe in tasklist at any sample (blender-mcp.exe is another image name);
  quick check before each template: no blender.exe, and 6 samples 1 s apart with mean < 10 % and max < 50 %;
         if it fails, wait_idle() (the full 3-minute rule) before the template.
usage: python gpu_idle.py <log>      (background waiter: returns when idle)"""
import collections
import subprocess
import sys
import time

WINDOW_S, STEP_S, MEAN_MAX, MAX_MAX = 180, 5, 10.0, 50.0


def sample():
    try:
        s = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30).stdout.strip().split(",")
        return float(s[0]), float(s[1])
    except Exception:
        return 100.0, float("nan")                          # an unreadable sample counts as busy


def blender_running():
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq blender.exe", "/NH"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return True
    return any(line.split()[0].lower() == "blender.exe" for line in out.splitlines() if line.strip())


def log_line(log, s):
    line = "%s %s" % (time.strftime("%H:%M:%S"), s)
    if log is not None:
        log.write(line + "\n")
        log.flush()
    return line


def wait_idle(log=None):
    """Block until the 3-minute rule holds; returns the window's readings."""
    n = WINDOW_S // STEP_S
    u, m, b = collections.deque(maxlen=n), collections.deque(maxlen=n), collections.deque(maxlen=n)
    k = 0
    while True:
        a, mem = sample()
        u.append(a)
        m.append(mem)
        b.append(blender_running())
        k += 1
        full = len(u) == n
        mean, mx = sum(u) / len(u), max(u)
        if k % 12 == 0 or (full and mean < MEAN_MAX and mx < MAX_MAX and not any(b)):
            log_line(log, "window %d samples: mean util %.1f %%, max %.0f %%, mem max %.0f MiB, blender.exe seen %s"
                     % (len(u), mean, mx, max(m), any(b)))
        if full and mean < MEAN_MAX and mx < MAX_MAX and not any(b):
            log_line(log, "GPU idle")
            return {"mean": mean, "max": mx, "mem_max": max(m), "samples": len(u)}
        time.sleep(STEP_S)


def quick_ok(log=None):
    if blender_running():
        log_line(log, "quick check: blender.exe running")
        return False
    u = []
    for _ in range(6):
        u.append(sample()[0])
        time.sleep(1)
    ok = (sum(u) / len(u) < MEAN_MAX) and (max(u) < MAX_MAX)
    log_line(log, "quick check: util %s -> %s" % (u, "ok" if ok else "busy"))
    return ok


if __name__ == "__main__":
    with open(sys.argv[1], "a", encoding="utf-8") as f:
        wait_idle(f)
