
import subprocess, sys
from pathlib import Path
raw = (Path("C:/Users/AhrixMarin/Desktop/otus_program/configs/otus_fastsim/envs/requirements.lock")).read_bytes()
text = raw.decode("utf-16")[:-2]
cur = text.split("\r\n")
frozen = [ln.strip() for ln in subprocess.run([str(Path("C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe")), "-m", "pip", "freeze", "--exclude-editable"], capture_output=True, text=True).stdout.splitlines() if ln.strip()]
merged = sorted(cur + ["onnx-ir==1.1.0", "onnxruntime-gpu==1.23.2", "onnxscript==0.7.2"], key=lambda s: s.lower())
a = [x.lower() for x in merged]; b = [x.lower() for x in frozen]
for i,(x,y) in enumerate(zip(a,b)):
    if x!=y:
        print("first diff at", i, repr(merged[i]), "vs freeze", repr(frozen[i]))
        print(merged[max(0,i-3):i+4]); print(frozen[max(0,i-3):i+4]); break
else:
    print("no diff in zip; len", len(a), len(b))
