from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/h1_h2_encoder_task_2026-10-19.md")
t = p.read_text(encoding="utf-8")

t = t.replace(
"""| sample | per-event ratio to identity | post. coverage68 /95 | point-map ensemble W1 (ratio) | posterior-sampling W1 (ratio) | distribution-level W1 (ratio) | improvement = 1 - ratio (remaining fraction) |
|---|---|---|---|---|---|---|
| J/psi | 1.0107 | 0.693 / 0.925 | 26.05 MeV (1.85) | 84.03 MeV (5.94) | **7.17 MeV (0.513)** | **48.7 %** |
| Upsilon 1S | 1.0316 | 0.689 / 0.925 | 86.27 MeV (1.04) | 123.40 MeV (1.49) | **27.42 MeV (0.330)** | **67.0 %** |
| Z | 1.0026 | 0.696 / 0.930 | 317.60 MeV (1.04) | 449.01 MeV (1.46) | **193.41 MeV (0.638)** | **36.2 %** |""",
"""Canonical run with the reproducible subset seed (stable identifier; verified identical across
`PYTHONHASHSEED` values, audit 2026-10-19 item 6):

| sample | per-event ratio to identity | post. coverage68 /95 | point-map ensemble W1 (ratio) | posterior-sampling W1 (ratio) | distribution-level W1 (ratio) | improvement = 1 - ratio (remaining fraction) |
|---|---|---|---|---|---|---|
| J/psi | 1.0177 | 0.702 / 0.927 | 24.42 MeV (1.732) | 78.83 MeV (5.574) | **7.17 MeV (0.513)** | **48.7 %** (51.3 % remaining) |
| Upsilon 1S | 0.9973 | 0.698 / 0.927 | 86.84 MeV (1.050) | 115.24 MeV (1.392) | **27.42 MeV (0.330)** | **67.0 %** (33.0 % remaining) |
| Z | 1.0212 | 0.705 / 0.933 | 325.25 MeV (1.066) | 468.89 MeV (1.528) | **193.41 MeV (0.638)** | **36.2 %** (63.8 % remaining) |""")

t = t.replace(
"""1. **The per-event inverse is at its identity ceiling** (ratio 1.00-1.03; Q2's analytic ceiling
   on this bench is ~0.997). Even with pairs, the event-level inverse cannot be improved.""",
"""1. **The per-event inverse is at its identity ceiling** (ratio 0.997-1.022; Q2's analytic
   ceiling on this bench is ~0.997). Even with pairs, the event-level inverse cannot be improved.""")

t = t.replace(
"""   pre-declared bands, but its pull std is unstable across seeds (1.06-1.65; a collapsed
   coordinate appears in some runs), so it is not certified as calibrated either.""",
"""   pre-declared bands, but its pull std is unstable across seeds and samples (1.05-1.64; a
   collapsed coordinate appears in some runs), so it is not certified as calibrated either.""")

t = t.replace(
"""**Evidence limits (2026-10-19).** H1 uses two seeds (0,1); the distribution arm is a
Richardson-Lucy prototype with a replay-measured 1-D mass kernel, **not a trained
distribution-level encoder** (that training is the next planned experiment).""",
"""**Evidence limits (2026-10-19).** H1 uses two seeds (0,1); the distribution arm is a
Richardson-Lucy prototype with a replay-measured 1-D mass kernel, **not a trained
distribution-level encoder** (that training is the next planned experiment). The canonical run
above uses a stable subset seed (fixed after the audit; the previous numbers came from a
`hash()`-salted seed and are superseded).""")

p.write_text(t, encoding="utf-8")
print("h1_h2 doc canonical numbers updated")
