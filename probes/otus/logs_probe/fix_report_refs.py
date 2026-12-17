from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
replacements = [
  ("contrast 1e-4 ± 1e-4, extrapolated first visibility N ≈ 1e6-1e8",
   "contrast 1e-4 ± 1e-4, extrapolated first visibility N ≈ 1e8"),
  ("（contrast 1e-4 ± 1e-4，外推首次可见 N≈1e6-1e8）",
   "（contrast 1e-4 ± 1e-4，外推首次可见 N≈1e8（10^7-10^9））"),
  ("extrapolated first visibility N ≈ 1e6-1e8",
   "extrapolated first visibility N ≈ 1e8 (1e7-1e9)"),
  ("contrast to the true card 1e-4 ± 1e-4 vs floor 0.047; amplitude tracks its init; extrapolated first visibility N ≈ 1e6-1e8",
   "contrast to the true card 1e-4 ± 1e-4 vs floor 0.047; amplitude tracks its init (no fixed point); extrapolated first visibility N ≈ 1e8"),
  ("extrapolated first visibility is 10^6-10^8 pairs (§3.4)",
   "extrapolated first visibility is ~10^8 pairs (§3.4)"),
]
for old, new in replacements:
    if old in t:
        t = t.replace(old, new)
        print("replaced:", old[:60])
    else:
        print("NOT FOUND:", old[:60])
p.write_text(t, encoding="utf-8")
