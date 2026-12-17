"""Fix subsection openings so each one states its own message first.

The skill's rule: the first sentence of a paragraph carries that paragraph's claim.
After the restructure several subsections open with a transition ("Everything above
is a statement about...") or repeat setup already given by the neighbouring one.
"""
import pathlib
import sys

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    # 1. the projection subsection must state the finding, not point backwards
    ("Everything above is a statement about the dimuon \\emph{mass}.",
     "The mass peak identifies a projection of the response, not its momentum and\n"
     "angular components separately. Everything above is a statement about the\n"
     "dimuon \\emph{mass}."),

    # 2. capacity subsection must lead with the result, not recap the previous three
    ("The previous three results all say the anchors are the constraint. That claim\n"
     "has a direct empirical test:",
     "A much smaller model does better with the same anchors. The previous three\n"
     "results all say the anchors are the constraint, and that claim has a direct\n"
     "empirical test:"),

    # 3. the instrument subsection must not open on the next subsection's subject
    ("The two truth routes disagree. To find out how much of that is the instrument\n"
     "rather than the model, hold the model fixed and change only the ensemble:",
     "The closure is a ten-percent instrument, and this section measures that number\n"
     "rather than asserting it. The two truth routes disagree; to find out how much of\n"
     "that is the instrument rather than the model, hold the model fixed and change\n"
     "only the ensemble:"),

    # 4. the truth-route subsection repeats setup the previous one just gave
    ("The closure uses truth kinematics rebuilt from the observed pairs, which folds the\n"
     "acceptance in but is not independent of the data. A second route was therefore run\n"
     "end to end:",
     "The two routes disagree cell by cell even though they agree on the total. A\n"
     "second route was run end to end:"),

    # 5. leftover bold label from the old Results preamble
    ("\\noindent\\textbf{What the $Z$ is and is not doing here.} The $Z$ enters this study\n"
     "twice and in opposite directions, and the two roles must not be conflated. It is\n"
     "\\emph{not} a resolution anchor:",
     "The $Z$ is the strongest validation and the weakest anchor, and the two roles\n"
     "must not be conflated. It is \\emph{not} a resolution anchor:"),

    # 6. a back-reference that no longer points anywhere useful after reordering
    ("The coverage limit above is not a limitation of the method; it follows from a\n"
     "property of the resonances themselves.",
     "The kinematic coverage stops where the resonances stop, not where the method\n"
     "does; that follows from a property of the resonances themselves."),
]

changed = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        changed += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {changed}/{len(FIX)} opening fixes")
