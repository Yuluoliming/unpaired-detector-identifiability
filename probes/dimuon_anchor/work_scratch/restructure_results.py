"""Restructure the Results section into a narrative with one message per subsection.

Blocks are MOVED, not rewritten, so every measured number survives unchanged. What
changes is the order, the section grouping, the subsection titles, and a handful of
topic sentences that now have to open a paragraph rather than continue one.

Run:  python work/restructure_results.py
"""
import pathlib
import re

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

START = s.index("\\section{Results}")
END = s.index("\\section{Discussion}")
head = s[:START]
body = s[START:END]
tail = s[END:]

# ---------------------------------------------------------------- split blocks
# everything before the first subsection stays as the Results preamble
first = body.index("\\subsection{")
preamble = body[:first]
rest = body[first:]

matches = list(re.finditer(r"\\subsection\{([^}]*)\}", rest))
blocks = {}
order = []
for i, m in enumerate(matches):
    end = matches[i + 1].start() if i + 1 < len(matches) else len(rest)
    title = m.group(1)
    blocks[title] = rest[m.start():end].rstrip() + "\n\n"
    order.append(title)

print(f"parsed {len(blocks)} blocks:")
for t in order:
    print("   ", t)


def take(title):
    """Pop a block by exact title, failing loudly if it is not there."""
    if title not in blocks:
        raise SystemExit(f"MISSING BLOCK: {title!r}\navailable: {sorted(blocks)}")
    b = blocks.pop(title)
    # replace the title with a new one supplied by the caller
    return b


def retitle(block, new):
    # lambda replacement: a plain string replacement is escape-processed by re,
    # which breaks on LaTeX such as $\sim$10\%
    return re.sub(r"\\subsection\{[^}]*\}",
                  lambda _m: "\\subsection{" + new + "}", block, count=1)


# ---------------------------------------------------------------- new assembly
NEW = []

# --- Results preamble: keep the scope table and the band definition; drop the
#     "maps onto four objectives" list, which the Introduction now carries.
pre = preamble
cut0 = pre.find("\\noindent\\textbf{How this section maps onto the four objectives")
cut1 = pre.find("\\noindent\\textbf{What the $Z$ is and is not doing here.}")
zpara = pre[cut1:] if cut1 != -1 else ""
if cut0 != -1 and cut1 != -1:
    pre = pre[:cut0] + pre[cut1:]
if cut1 != -1:
    pre = pre[: pre.find("\\noindent\\textbf{What the $Z$ is and is not doing here.}")]

NEW.append(pre.replace("\\section{Results}", "\\section{Scope and conventions}", 1).lstrip() + "\n\n")

# --- Section 2: setup
NEW.append("\\section{Measurement setup}\n\n")
for old, new in [
    ("Anchoring on measured resonance widths", "Anchoring on measured resonance widths"),
    ("A neural conditional density for the response", "A conditional density for the response"),
    ("Closure and a genuine extrapolation", "The closure test"),
]:
    NEW.append(retitle(take(old), new))

# --- Section 3: what is constrained
NEW.append("\\section{What the resonance anchors constrain}\n\n")
NEW.append(retitle(take("What the mass peak can and cannot identify"),
                   "The identified object is a projection of the response"))
NEW.append(retitle(take("The response is anchored in $p_T$, not in mass"),
                   "The projection is anchored in $p_T$, not in mass"))
NEW.append(retitle(take("What is not identifiable"),
                   "The weakest direction, and what it means"))
NEW.append(take("A Rochester-style baseline"))
NEW.append("\\subsection{Model capacity is not the constraint}\n\n")
NEW.append("The previous three results all say the anchors are the constraint. That claim\n"
           "has a direct empirical test: give a much smaller model the same anchors and ask\n"
           "whether it does worse. It does not --- it does better, and the following two\n"
           "subsections measure that from opposite ends, first with a parameter ladder and\n"
           "then with a pairwise comparison against the same family.\n\n")
NEW.append(take("Benchmark against simpler and stronger baselines"))
NEW.append(take("Comparison with an analytic Rochester-type family"))

# --- Section 4: how much information
NEW.append("\\section{How much information is needed}\n\n")
NEW.append(take("How many anchor cells are needed"))
NEW.append(retitle(take("How much information is needed"),
                   "A synthetic budget for comparison"))

# --- Section 5: what limits the measurement
NEW.append("\\section{What limits the measurement}\n\n")
NEW.append("Everything above reports a number and treats it as a measurement. This section\n"
           "asks how much of each number is the instrument. The three limits that follow are\n"
           "independent --- one comes from the truth ensemble, one from the choice of truth\n"
           "route, one from the finite size of the reference sample --- and they are quoted\n"
           "separately because they do not cancel.\n\n")
NEW.append(retitle(take("The closure instrument, calibrated"),
                   "The closure is a $\\sim$10\\% instrument"))
NEW.append(take("The same closure with a generator-truth prior"))
NEW.append(retitle(take("Two independent truth routes"),
                   "The two truth routes disagree per cell"))
NEW.append(retitle(take("Held-out events, and why the pass count is not a stable statistic"),
                   "The pass count is not a stable statistic"))
NEW.append(retitle(take("The tail is required and cannot be calibrated here"),
                   "The tail cannot be calibrated from a line shape"))
NEW.append(take("Spectral closure and its limit"))

# --- Section 6: where it stops
NEW.append("\\section{Where the calibration stops}\n\n")
NEW.append("A calibration is only useful if its boundary is stated as precisely as its\n"
           "accuracy. Three boundaries are measured here: one kinematic direction that no\n"
           "pair-level observable recovers, one resonance that cannot serve as an anchor, and\n"
           "the class of detector for which the method transfers.\n\n")
NEW.append(retitle(take("No reconstructed-pair observable recovers the azimuthal direction"),
                   "No pair-level observable recovers the azimuthal resolution"))
Z = ("\\subsection{The $Z$ is a validation, not an anchor}\n\\label{sec:zanchor}\n\n" + zpara.lstrip() + "\n\n")
NEW.append(Z)
NEW.append(retitle(take("The $Z$ window decomposed with data-driven backgrounds"),
                   "The $Z$ window decomposed with data-driven backgrounds"))
NEW.append(take("Where resonance anchoring stops, and why"))
NEW.append(take("Where this generalises, and where it stops"))

# the prior construction is Methods material: it describes how an input was made,
# not what was measured with it
genprior = take("A generator-side prior, and what it needs")

# --- anything left over is a defect, not a silent drop
# the development history is placed in Methods by direct search below, so it must
# not also be appended here
blocks.pop("The pseudo-truth construction, and the defect it contained", None)
if blocks:
    print("\nWARNING: unplaced blocks:", list(blocks))
    for t in list(blocks):
        NEW.append(blocks.pop(t))

new_body = "".join(NEW)

# ---------------------------------------------------------------- move dev history to Methods
m = re.search(r"\\subsection\{The pseudo-truth construction, and the defect it contained\}.*?(?=\\subsection|\\section|\\end\{document\})",
              s, re.S)
devnote = ""
if m:
    devnote = m.group(0)
    s = s[:m.start()] + s[m.end():]

if genprior:
    idx = s.index("\\section*{Data and code availability}")
    s = s[:idx] + genprior + "\n" + s[idx:]

if devnote:
    anchor = "\\section*{Data and code availability}"
    k = NEW and 0
    idx = s.index(anchor)
    note = ("\\subsection*{A note on the truth construction}\n\\label{sec:boostfix}\n\n"
            + devnote.split("\n", 2)[2].lstrip() + "\n\n")
    s = s[:idx] + note + s[idx:]

s = s[:s.index("\\section{Results}")] + new_body + s[s.index("\\section{Discussion}"):]
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("\nrewrote the Results body")
