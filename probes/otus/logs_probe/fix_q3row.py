from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old = "| Q3 | can the project's diagnostics certify the response? | **No** for 3 of 4 families: marginal metrics exactly permutation-invariant; pair-pT KS/C2ST miss a 100 % response failure; robust width misses tails; width panel misses common mode; encoder metric *rewards* narrowing |"
new = "| Q3 | can the project's diagnostics certify the response? | **each of the 4 families has a blind spot**: marginal metrics exactly permutation-invariant; pair-pT KS/C2ST miss a 100 % response failure; robust width misses tails; width panel misses common mode; encoder metric *rewards* narrowing |"
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("Q3 row fixed")
