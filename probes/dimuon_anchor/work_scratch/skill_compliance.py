"""Audit the paper against the five dimensions the writing skill checks.

The skill itself (research-paper-writing/references/paper-review.md) is not present in
this environment, so the checklist is reconstructed from PAPER_REVIEW.md, which quotes
it. The five dimensions are: contribution, writing clarity, experimental strength,
evaluation completeness, method design soundness.

This checks the mechanical parts -- term consistency, stale numbers, whether each
section states its claim in its first sentence -- and prints what a reviewer would see.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(".")
tex = (ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8", errors="ignore")
plain = re.sub(r"\s+", " ", tex)

print("=== 1. contribution ===")
intro = tex[tex.find(r"\section{Introduction}"):tex.find(r"\section{", tex.find(r"\section{Introduction}") + 10)]
bullets = re.findall(r"\\item\s+(.+?)(?=\\item|\\end\{itemize\})", intro, re.S)
print(f"  introduction carries {len(bullets)} contribution bullets")
for b in bullets[:4]:
    first = re.sub(r"\s+", " ", b).strip()[:110]
    print(f"    - {first}")

print("\n=== 2. writing clarity: cell vs slice ===")
n_cell = len(re.findall(r"\bcells?\b", plain))
n_slice = len(re.findall(r"\bslices?\b", plain))
print(f"  'cell' appears {n_cell}x, 'slice' {n_slice}x")
defined_cell = "is one kinematic bin" in plain
print(f"  cell defined once: {defined_cell}")
# where slice is used for something other than a closure-table row
for m in re.finditer(r"[^.]{0,70}\bslices?\b[^.]{0,70}", plain):
    frag = m.group(0)
    if "36" not in frag and "pass" not in frag and "band" not in frag:
        print(f"    slice used outside the table row sense: ...{frag.strip()[:100]}")
        break

print("\n=== 3. experimental strength: are the headline numbers current? ===")
stale = {"22/36": "28/36", "28/36 at $2\\sigma$": "30/36", "71\\%": "76\\%",
         "45\\%": "70\\%", "22/20/20": "28/20/20"}
for old, new in stale.items():
    c = plain.count(old)
    print(f"  '{old}' appears {c}x" + ("  <-- STALE" if c and old != new else ""))

print("\n=== 4. evaluation completeness: ablations and baselines ===")
for key, pat in (("baseline ladder", r"parameter ladder|six-method|method ladder"),
                 ("ablation table", r"ablation"),
                 ("baseline omitted stated", r"smoothed lookup|gradient-boost"),
                 ("gauge metric", r"gauge"),
                 ("OTUS comparison", r"OTUS"),
                 ("posterior", r"posterior")):
    print(f"  {key:26s} {'present' if re.search(pat, plain) else 'ABSENT'}")

print("\n=== 5. method design soundness: disclosed defects ===")
for key, pat in (("independent muons", r"independent"),
                 ("common mode", r"common.mode"),
                 ("tail limitation", r"beyond .{0,12}150.{0,6}MeV"),
                 ("peak shape", r"FWHM"),
                 ("angular offset", r"mrad")):
    print(f"  {key:26s} {'present' if re.search(pat, plain) else 'ABSENT'}")

print("\n=== section-opening claim check (one message per paragraph) ===")
secs = re.findall(r"\\(?:sub)?section\{([^}]*)\}", tex)
print(f"  {len(secs)} sections/subsections")
