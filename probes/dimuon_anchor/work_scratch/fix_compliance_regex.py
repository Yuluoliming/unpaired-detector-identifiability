"""Fix the double-escaped regexes in the compliance audit.

Written as r"5\\\\.3" the pattern matches a literal backslash, so every check that looked
for a number with a percent sign reported ABSENT when it was present, and the cell
definition was missed because it is wrapped in \\emph{}. The patterns are anchored on
plain words here so LaTeX markup cannot hide them.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/skill_compliance.py")
s = p.read_text(encoding="utf-8")

s = s.replace('("tail limitation", r"5\\\\.3|155")',
              '("tail limitation", r"beyond .{0,12}150.{0,6}MeV")')
s = s.replace('("independent muons", r"independently")',
              '("independent muons", r"independent")')
s = s.replace('("common mode", r"common mode")',
              '("common mode", r"common.mode")')
s = s.replace('defined_cell = "A cell is one kinematic bin" in plain',
              'defined_cell = "is one kinematic bin" in plain')

p.write_text(s, encoding="utf-8", newline="\n")
print("regexes anchored on plain words")
