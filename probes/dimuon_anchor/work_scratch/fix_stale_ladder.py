"""Two stale numbers in the ablation narrative.

The ladder artifact says the full family passes 16/21 = 76% out of sample and the
no-eta variant 2/21 = 10%, a drop of 66 percentage points. The paper still says
"71% -> 10%, costs 61 percentage points" in two places, from before the benchmark was
recomputed on the v17 checkpoint.

Both sentences describe the same measurement, so both change together.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""$a\oplus b\,p_T$ with no $\eta$ term --- costs $61$ percentage points of held-out
pass fraction ($71\%\to10\%$), more than every other simplification combined.""",
     r"""$a\oplus b\,p_T$ with no $\eta$ term --- costs $66$ percentage points of held-out
pass fraction ($76\%\to10\%$), more than every other simplification combined."""),

    (r"""exactly what the $71\%\to10\%$ collapse above reports: removing the $|\eta$""",
     r"""exactly what the $76\%\to10\%$ collapse above reports: removing the $|\eta$"""),
]
applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} stale-number fixes")
