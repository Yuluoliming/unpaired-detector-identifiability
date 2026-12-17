"""Fix the closure caption: 12 fitted slices, 8 closing, 13 of 24 held out.

The v26 fit uses 12 anchor cells, so the in-sample count is 12 not 11, of which 8 close;
the held-out count is 13 of 24. Written to a file because the LaTeX backslashes in a
shell heredoc hit Python's string parser.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")

old = (
    "headline $21/36$ mixes two different things: 11 of the 16 $J/\\psi$ slices are the\n"
    "ones the response was \\emph{fitted} on, so they cannot count as validation. Of the\n"
    "24 held-out slices --- 4 unused $J/\\psi$ cells, all of $\\psi(2S)$\n"
    "and all of $\\Upsilon(1S)$ --- 17 of 24 close within $10\\%$."
)
new = (
    "headline $21/36$ mixes two different things: 12 of the 16 $J/\\psi$ slices are the\n"
    "ones the response was \\emph{fitted} on, so they cannot count as validation, and 8 of\n"
    "those 12 close. Of the 24 held-out slices --- 4 unused $J/\\psi$ cells, all of\n"
    "$\\psi(2S)$ and all of $\\Upsilon(1S)$ --- 13 of 24 close within $10\\%$."
)
assert old in s, "caption not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("caption updated")
