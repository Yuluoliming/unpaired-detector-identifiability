from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_shape_scan.py")
lines = p.read_text(encoding="utf-8").splitlines()
for i in range(405, 420):
    print(i+1, repr(lines[i]))
