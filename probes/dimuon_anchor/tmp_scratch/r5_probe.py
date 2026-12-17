import re
from pathlib import Path
files = ["C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/make_pairs.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_perbin.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/analytic_jacobian.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py"]
for rel in files:
    p = Path(rel)
    txt = p.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n#### " + rel + " (" + str(len(txt)) + " lines)")
    for i,l in enumerate(txt,1):
        s=l.strip()
        if re.search(r"sys\.path|parents\[|add_argument\(|^def main|^def [a-z_]+\(|^(ANCHOR_FIT|HISTS|MIN_DATA|WORK|ROOT|HERE|OUT|DATA)\b|Path\(__file__\)", s):
            print(f"{i}: {s[:150]}")