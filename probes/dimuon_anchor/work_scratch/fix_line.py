import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
lines = p.read_text(encoding="utf-8").splitlines()
for i, ln in enumerate(lines):
    if "momentum scale to" in ln and "percentage points" in ln:
        lines[i] = ("momentum scale to $0.008$ percentage points ($0.0006$, $0.0018$ "
                    "and $0.0075$ in the three regions). The relative resolution")
        print("fixed line", i + 1)
p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
s = p.read_text(encoding="utf-8")
print("remaining 0.005:", s.count("0.005"), " 0.008 count:", s.count("0.008"))
