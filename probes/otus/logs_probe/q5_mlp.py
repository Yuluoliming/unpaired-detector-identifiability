from pathlib import Path
t = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_forward_budget.py").read_text(encoding="utf-8")
i = t.find("def mlp(")
print(t[i:i+700])
i = t.find("def load_sample_data(")
print("\n=== load_sample_data keys ===")
print(t[i:i+1400])
