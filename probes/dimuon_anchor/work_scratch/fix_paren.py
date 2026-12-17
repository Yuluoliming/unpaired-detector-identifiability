import pathlib, ast
FILES = ["C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_encoder.py",
         "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_forward.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py"]
INS = "from otus_core import rebuild_at_mass_4vec  # corrected inverse boost"

def load(p):
    raw = p.read_bytes(); return raw.decode("utf-8-sig"), raw.startswith(b"\xef\xbb\xbf")
def save(p, s, bom):
    p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")

for f in FILES:
    p = pathlib.Path(f); s, bom = load(p)
    lines = s.split("\n")
    # 1. drop every previously inserted INS line (wherever it landed)
    lines = [l for l in lines if l.strip() != INS]
    # 2. find the 'from otus_core' import, then skip to the end of the statement
    idx = next((k for k,l in enumerate(lines) if l.startswith("from otus_core")), None)
    if idx is None:
        print(f"  {f}: no otus_core import"); continue
    end = idx
    if lines[idx].rstrip().endswith("("):
        while end < len(lines) and not lines[end].startswith(")"):
            end += 1
    lines.insert(end + 1, INS)
    s = "\n".join(lines)
    save(p, s, bom)
    ast.parse(s)
    print(f"  {f:34s} OK  inserted after line {end+1}")
