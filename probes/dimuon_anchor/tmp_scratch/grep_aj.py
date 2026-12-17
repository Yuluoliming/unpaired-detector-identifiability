
from pathlib import Path
p=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\code\ml\analytic_jacobian.py")
lines=p.read_text(encoding="utf-8").splitlines()
for i,l in enumerate(lines):
    if any(k in l for k in ["w_analytic","sigma_meas","fisher","W_ANALYTIC","def g_","def width"]):
        print(f"{i+1}: {l}")
