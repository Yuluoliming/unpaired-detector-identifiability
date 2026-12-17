from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/calibration/README.md")
t = p.read_text(encoding="utf-8")
old = "## Status"
new = """## Status

**Empirical confirmation from the Run J paired arm (2026-10-18, artifact-measured):** the
paired NLL on this surrogate drives the CMS structured amplitude scale from the declared 1.10
to **0.9985** and delivers a 1S peak of **0.918x CMS** - i.e. the surrogate implies a *different*
amplitude than the CMS-declared calibration, exactly as the domain boundary predicts. It is a
working machinery/data-path demonstration, not a CMS calibration input.
"""
if "Empirical confirmation" not in t:
    t = t.replace(old, new, 1)
    p.write_text(t, encoding="utf-8")
    print("README updated")
else:
    print("already present")
