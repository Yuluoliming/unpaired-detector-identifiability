import subprocess, pathlib
lock = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim\envs") / "requirements.lock"
head = subprocess.run(["git", "-C", r"C:\Users\AhrixMarin\Desktop\otus_program\archive\git_history\otus_fastsim_repo", "show", "HEAD:envs/requirements.lock"],
                      capture_output=True)
assert head.returncode == 0, head.stderr
old = head.stdout.decode("utf-16").replace("\r\n", "\n").splitlines()
new = lock.read_bytes().decode("utf-16").replace("\r\n", "\n").splitlines()
print("old_lines", len(old), "new_lines", len(new))
print("added:", [l for l in new if l not in old])
print("removed:", [l for l in old if l not in new])
print("order_preserved", [l for l in new if l in old] == old)
print("bytes", lock.stat().st_size)
