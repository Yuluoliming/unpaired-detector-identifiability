import pathlib, ast, re
FILES = ["C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py",
         "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_encoder.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_forward.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py"]

def load(p):
    raw = p.read_bytes(); return raw.decode("utf-8-sig"), raw.startswith(b"\xef\xbb\xbf")
def save(p, s, bom):
    p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")

for f in FILES:
    p = pathlib.Path(f); s, bom = load(p)
    changed = []

    # (a) undo docstring damage: "lorentz_boost_dimuon, rebuild_at_mass_4vec(" -> "lorentz_boost_dimuon("
    if "lorentz_boost_dimuon, rebuild_at_mass_4vec" in s and "def " not in s.split("lorentz_boost_dimuon, rebuild_at_mass_4vec")[0][-80:]:
        s = s.replace("lorentz_boost_dimuon, rebuild_at_mass_4vec", "lorentz_boost_dimuon")
        changed.append("docstring")

    # (b) ensure a dedicated import line exists (insert after the first import block line)
    if "rebuild_at_mass_4vec" in s and "import rebuild_at_mass_4vec" not in s:
        m = re.search(r"^from otus_core[^\n]*\n", s, flags=re.M)
        ins = "from otus_core import rebuild_at_mass_4vec  # corrected inverse boost\n"
        s = s[:m.end()] + ins + s[m.end():]
        changed.append("import")

    if changed:
        save(p, s, bom)
    ast.parse(s)
    defined = "import rebuild_at_mass_4vec" in s or "rebuild_at_mass_4vec," in s.split("def ")[0]
    print(f"  {f:36s} changed={','.join(changed) or '-':16s} imported={defined}")
