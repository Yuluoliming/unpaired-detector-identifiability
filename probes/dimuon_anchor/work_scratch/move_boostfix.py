import pathlib, re
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
start = s.index(r"\subsection{The pseudo-truth construction, and the defect it contained}")
end_marker = "and the difference is the size of the\ndefect.\n"
end = s.index(end_marker) + len(end_marker)
block = s[start:end]
s = s[:start] + s[end:]
print(f"removed the misplaced block ({len(block)} chars)")
# find the end of the enclosing figure
lines = s.split("\n")
fig_start = next(i for i,l in enumerate(lines) if l.strip().startswith(r"\begin{figure}") and i < 400)
fig_end = next(i for i,l in enumerate(lines) if i > fig_start and l.strip().startswith(r"\end{figure}"))
print(f"  enclosing figure: lines {fig_start+1}-{fig_end+1}")
lines.insert(fig_end+1, "")
lines.insert(fig_end+2, block.rstrip())
s = "\n".join(lines)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("reinserted after \\end{figure}")
