import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{The pseudo-truth"))
i1 = next(k for k,l in enumerate(lines) if k > i0 and "defect." in l)
print(f"block spans lines {i0+1}..{i1+1}")
print(f"  last line: {lines[i1]!r}")
head, sep, tail = lines[i1].partition("defect.")
block = lines[i0:i1] + [head + "defect."]
rest_of_caption = tail.strip()
print(f"  caption remainder: {rest_of_caption[:70]!r}")
lines[i0:i1+1] = [rest_of_caption] if rest_of_caption else []
fig_end = next(k for k,l in enumerate(lines) if k >= i0-8 and l.strip() == r"\end{figure}")
print(f"  \\end{{figure}} at line {fig_end+1}; inserting after")
lines[fig_end+1:fig_end+1] = [""] + block
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("done")
