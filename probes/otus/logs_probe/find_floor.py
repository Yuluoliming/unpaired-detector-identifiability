from pathlib import Path
import re
for p in Path("scripts_joint").glob("*.py"):
    t = p.read_text(encoding="utf-8", errors="ignore")
    if "def _sigma_floor" in t or "class CylindricalFlowStep" in t:
        print("FILE:", p)
