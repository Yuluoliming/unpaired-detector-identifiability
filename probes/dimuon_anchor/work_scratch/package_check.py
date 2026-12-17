"""Final package check: is there anything a reader or a reproducer still needs?

Checks the artefacts a paper package must carry, rather than trusting that they exist:
the PDF, every cited figure, the generated tables, the reproducibility script, the
manifest, the audit trail, the deliverable contract and the selftest.
"""
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(".")
tex = (ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8", errors="ignore")

needed = {
    "paper PDF": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf",
    "reproducibility script": "reproduce.sh",
    "manifest": "MANIFEST.sha256",
    "audit trail": "AUDIT.md",
    "protocol": "PROTOCOL.md",
    "deliverable contract": "FASTSIM.md",
    "selftest": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py",
    "delivered checkpoint": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "comparison against OTUS": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/otus_comparison.json",
    "gauge measurement": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",
    "peak-shape limitation": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/core_shape_compare.json",
    "shape/closure trade-off": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v22_tradeoff.json",
    "tail measurement": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_preservation.json",
    "parameter posterior": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/parameter_posterior.json",
    "per-event posterior": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_posterior.json",
}
missing = []
for name, rel in needed.items():
    ok = (ROOT / rel).exists()
    print(f"  {'OK  ' if ok else 'MISS'}  {name:32s} {rel}")
    if not ok:
        missing.append(rel)

print()
# every includegraphics must resolve inside one of the graphicspath roots
gp = re.search(r"\\graphicspath\{((?:\{[^}]*\})+)\}", tex)
roots = re.findall(r"\{([^}]*)\}", gp.group(1)) if gp else ["figures/"]
graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex)
print(f"  {len(graphics)} figures cited, searching {len(roots)} roots")
fig_missing = []
for g in set(graphics):
    found = any((ROOT / "paper" / r.replace("../", "") / g).exists() for r in roots)
    if not found:
        found = any((ROOT / r.replace("../", "") / g).exists() for r in roots)
    if not found:
        fig_missing.append(g)
print(f"  {'OK  ' if not fig_missing else 'MISS'}  figures resolve"
      + ("" if not fig_missing else f": {fig_missing}"))

# generated tables
tables = re.findall(r"\\input\{(tables/[^}]*)\}", tex)
print(f"\n  {len(tables)} generated tables referenced")
for t in tables:
    ok = (ROOT / "paper" / (t if t.endswith(".tex") else t + ".tex")).exists()
    print(f"  {'OK  ' if ok else 'MISS'}  {t}")
    if not ok:
        missing.append(t)

# the manifest must cover the paper's own artifacts
man = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8")
clean = tex.replace("\\_", "_")
cited = re.findall(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/[\w/\-\.]+\.json", clean)
uncited = [c for c in set(cited) if c not in man]
print(f"\n  {len(set(cited))} artifacts cited in the paper, "
      f"{len(uncited)} absent from the manifest")
if uncited:
    print(f"    {sorted(uncited)[:6]}")

print()
ok = not missing and not fig_missing and not uncited
print("PACKAGE COMPLETE" if ok else "PACKAGE INCOMPLETE")
raise SystemExit(0 if ok else 1)
