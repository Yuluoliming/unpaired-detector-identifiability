import pathlib, ast, re

def load(p):
    raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
    return raw.decode("utf-8-sig"), bom
def save(p, s, bom):
    p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")

# 1. repair the broken import line in encoder_kinfit.py
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py")
s, bom = load(p)
broken = "from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon,\n"
fixed  = "from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon\n"
if broken in s:
    s = s.replace(broken, fixed, 1)
    save(p, s, bom); print("repaired the broken import in encoder_kinfit.py")
ast.parse(s)

# 2. append a dedicated import line to every file that now uses the new function
FILES = ["C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py",
         "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_encoder.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_forward.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py"]
IMPORT = "from otus_core import rebuild_at_mass_4vec  # corrected inverse boost\n"
for f in FILES:
    p = pathlib.Path(f)
    s, bom = load(p)
    if "rebuild_at_mass_4vec" not in s:
        print(f"  skip {f}: not using the new function"); continue
    # remove any stray inline insertion of the name on an import line
    s = re.sub(r"(from otus_core import [^\n]*?)\s*rebuild_at_mass_4vec,?", r"\1", s)
    if IMPORT not in s:
        # insert right after the first 'from otus_core' import line
        m = re.search(r"^from otus_core[^\n]*\n", s, flags=re.M)
        if m:
            s = s[:m.end()] + IMPORT + s[m.end():]
        else:
            m2 = re.search(r"^import numpy[^\n]*\n", s, flags=re.M)
            s = s[:m2.end()] + IMPORT + s[m2.end():] if m2 else IMPORT + s
    save(p, s, bom)
    ast.parse(s)
    ok = "from otus_core import rebuild_at_mass_4vec" in s
    print(f"  {'OK  ' if ok else 'FAIL'} {f}")
