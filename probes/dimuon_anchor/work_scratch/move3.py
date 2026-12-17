import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i0 = next(k for k,l in enumerate(lines) if l.startswith(r"\subsection{The pseudo-truth"))
# the block occupies 26 lines; the last one starts with "defect." and continues the caption
i1 = i0 + 25
assert lines[i1].startswith("defect."), repr(lines[i1][:60])
head, tail = lines[i1].split("defect.", 1)
block = lines[i0:i1] + ["defect."]
remainder = ("defect." + tail)
lines[i0:i1+1] = [remainder.lstrip("defect.").strip()] if tail.strip() else []
print(f"block = {len(block)} lines; caption remainder = {lines[i0][:60]!r}")
fig_end = next(k for k,l in enumerate(lines) if k >= i0-6 and l.strip() == r"\end{figure}")
print(f"figure ends at line {fig_end+1}")
lines[fig_end+1:fig_end+1] = [""] + block
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("done")
