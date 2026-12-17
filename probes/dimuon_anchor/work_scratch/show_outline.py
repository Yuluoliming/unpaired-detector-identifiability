import re, pathlib, sys
s = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
pat = re.compile(r"^\\(section|subsection)\{([^}]*)\}", re.M)
for m in pat.finditer(s):
    if m.group(1) == "section":
        print("\n## " + m.group(2))
    else:
        print("   - " + m.group(2))
print(f"\nlines: {s.count(chr(10))+1}")
