import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith("anchor-only method above, which uses no paired events at all"))
new = r"""anchor-only method above, which uses no paired events at all. We also delimit what
is \emph{not} identifiable: tails, correlated components and the event-level common
mode are not determined by the anchors.""".split("\n")
lines[i:i+3] = new
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("abstract grammar fixed")
