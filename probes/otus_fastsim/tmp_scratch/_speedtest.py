
import sys, time
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import requests, urllib3
urllib3.disable_warnings()
from t7a_download import record_meta
rec = record_meta("12354")
print(rec["https_url"], rec["size"], rec["adler32_hex"])
s = requests.Session(); s.verify = False
t0 = time.time(); n = 0
with s.get(rec["https_url"], headers={"Range": "bytes=0-%d" % (200<<20 - 1)}, stream=True, timeout=60) as r:
    print("status", r.status_code, "len", r.headers.get("Content-Length"))
    for b in r.iter_content(chunk_size=8<<20):
        n += len(b)
        if time.time() - t0 > 15:
            break
dt = time.time() - t0
print("downloaded %.1f MB in %.1f s = %.1f MB/s" % (n/1e6, dt, n/1e6/dt))
