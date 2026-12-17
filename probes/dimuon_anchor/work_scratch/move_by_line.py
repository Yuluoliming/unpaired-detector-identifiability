import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{The pseudo-truth"))
i1 = next(k for k,l in enumerate(lines) if k > i0 and l.strip() == "defect.")
print(f"block lines {i0+1}-{i1+1}:")
for k in range(i0, i1+1): print(f"  {k+1}: {lines[k][:80]}")
block = lines[i0:i1+1]
del lines[i0:i1+1]
# find the figure that enclosed it
fig_end = next(k for k,l in enumerate(lines) if l.strip() == r"\end{figure}")
print(f"  inserting after line {fig_end+1} (\\end{{figure}})")
lines[fig_end+1:fig_end+1] = [""] + block
s = "\n".join(lines)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("moved")
