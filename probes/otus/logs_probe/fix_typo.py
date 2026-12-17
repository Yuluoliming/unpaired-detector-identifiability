from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8").replace("Delperhs", "Delphes")
p.write_text(t, encoding="utf-8")
print("typo fixed")
