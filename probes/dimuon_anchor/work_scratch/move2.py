import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{The pseudo-truth"))
i1 = next(k for k,l in enumerate(lines) if k > i0 and l.strip().endswith("defect."))
block = lines[i0:i1+1]
print(f"block = lines {i0+1}..{i1+1} ({len(block)} lines)")
del lines[i0:i1+1]
# the enclosing figure now ends at the next \end{figure}
fig_end = next(k for k,l in enumerate(lines) if k >= i0-5 and l.strip() == r"\end{figure}")
print(f"figure ends at line {fig_end+1}; inserting after it")
lines[fig_end+1:fig_end+1] = [""] + block
s = "\n".join(lines)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("moved")
for k in range(fig_end-2, min(fig_end+5, len(lines))):
    print(f"  {k+1}: {lines[k][:78]}")
