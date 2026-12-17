import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = r"""What would change the last statement is a truth ensemble that is genuinely
independent of the data being calibrated, and \S\ref{sec:extra} identifies the other
route: an opening-angle observable, which needs no new data, would recover the
azimuthal direction that the mass is blind to, by a factor between one and five
depending on how much of the decay-angle distribution can be modelled."""
new = r"""Two things would change it, and neither is available here. A truth ensemble that
is genuinely independent of the data being calibrated would separate the response
from the ensemble. And the azimuthal direction itself is not recoverable from any
observable formed from the reconstructed pair: \S\ref{sec:extra} measures three
candidate constructions and finds at most a factor $1.1$, because the decay
orientation enters the pair kinematics three orders of magnitude above the effect.
That direction needs information from below the pair --- track segments or hits ---
which is a different data set."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("closing paragraph corrected to the measured negative result")
