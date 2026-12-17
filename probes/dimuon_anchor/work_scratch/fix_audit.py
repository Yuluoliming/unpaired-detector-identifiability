import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''TEX = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
TEX_FLAT = re.sub(r"\\s+", " ", TEX)''',
'''TEX = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
# numbers also live in \\input tables, so scan those too
for tf in sorted((ROOT / "paper" / "tables").glob("*.tex")):
    TEX += "\\n" + tf.read_text(encoding="utf-8")


def normalise(t: str) -> str:
    """Reduce LaTeX to something a plain substring can be searched in."""
    t = t.replace(r"\\%", "%").replace(r"\\sigma", "sigma").replace("$", "")
    t = re.sub(r"\\\\times10\\^\\{(-?\\d+)\\}", lambda m: f"e{int(m.group(1)):d}", t)
    t = re.sub(r"\\\\times\\s*10\\^\\{(-?\\d+)\\}", lambda m: f"e{int(m.group(1)):d}", t)
    t = t.replace("\\\\", "").replace("{", "").replace("}", "")
    t = t.replace("\\\\,", "").replace("~", " ")
    t = re.sub(r"\\s+", " ", t)
    return t


TEX_FLAT = normalise(TEX)''')
s = s.replace('''        probe = expected.replace(r"\\%", "%").replace(r"\\sigma", "sigma")
        probe_tex = probe.replace("\\\\", "")''',
'''        probe_tex = normalise(expected)''')
s = s.replace('''          f"{sc['all_cells']['sigma_weakest']:.1e}".replace("e-04", r"\\times10^{-4}"),''',
              '''          f"{sc['all_cells']['sigma_weakest']:.1e}",''')
p.write_text(s, encoding="utf-8", newline="\n")
import ast; ast.parse(s)
print("audit now normalises LaTeX and scans the \\\\input tables")
