import subprocess, pathlib
py = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\.venv") / "Scripts" / "python.exe"
fr = subprocess.run([str(py), "-m", "pip", "freeze", "--exclude-editable"], capture_output=True, text=True)
freeze = [l for l in fr.stdout.replace("\r\n", "\n").splitlines() if "==" in l]
lock = (pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim\envs") / "requirements.lock").read_bytes().decode("utf-16").replace("\r\n", "\n").splitlines()
print("freeze_lines", len(freeze), "lock_lines", len(lock))
print("identical_sets", set(freeze) == set(lock), "order_equal", freeze == lock)
print("lock_only", sorted(set(lock) - set(freeze)))
print("freeze_only", sorted(set(freeze) - set(lock)))
print([l for l in lock if l.split("==")[0].lower() in {"onnxscript", "onnx-ir", "onnxruntime-gpu", "onnxruntime", "onnx", "torch", "zuko"}])
