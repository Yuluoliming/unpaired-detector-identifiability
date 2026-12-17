
import subprocess
from pathlib import Path
lock = Path("C:/Users/AhrixMarin/Desktop/otus_program/configs/otus_fastsim/envs/requirements.lock")
old = subprocess.run(["git","show","HEAD:envs/requirements.lock"], cwd=r"C:\Users\AhrixMarin\Desktop\otus_program\archive\git_history\otus_fastsim_repo", capture_output=True)
print("git rc", old.returncode, "bytes", len(old.stdout), "err", old.stderr[:200])
old_t = old.stdout.decode("utf-16")[:-2].split("\r\n")
new_t = lock.read_bytes().decode("utf-16")[:-2].split("\r\n")
print("old lines", len(old_t), "new lines", len(new_t))
added = [l for l in new_t if l not in old_t]
removed = [l for l in old_t if l not in new_t]
print("added:", added)
print("removed:", removed)
print("order preserved:", [l for l in new_t if l in old_t] == old_t)
