from pathlib import Path
t = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_paired.py").read_text(encoding="utf-8")
i = t.find("CONFIG")
print(t[i-200:i+1600])
print("\nCALIBRATION_BANDS:")
j = t.find("CALIBRATION_BANDS")
print(t[j:j+400])
