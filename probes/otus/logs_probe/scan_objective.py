import json
from pathlib import Path
# confirm Upsilon appears in the selection objective by reading the script's worst computation
import re
t = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_shape_scan.py").read_text(encoding="utf-8")
i = t.find("def worst_for_factors")
print(t[i:i+500])
