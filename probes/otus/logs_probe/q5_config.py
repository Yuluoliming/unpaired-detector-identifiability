from pathlib import Path
import re
t = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_forward_budget.py").read_text(encoding="utf-8")
# print CONFIG dict block and run_sample start
i = t.find("CONFIG = {")
print(t[i:i+2200])
j = t.find("def run_sample")
print("\n\n===== run_sample =====")
print(t[j:j+3000])
