import re, hashlib, shutil, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN = ROOT / "paper" / "main.tex"
SNIP = ROOT / "paper" / "snippets" / "anchor_table.tex"
BAK = ROOT / "paper" / "main.tex.bak_round5_a5pre"

text = MAIN.read_text(encoding="utf-8")
text = text.replace("\r\n", "\n")
if not BAK.exists():
    shutil.copyfile(MAIN, BAK)

def ws(s):
    return r"\s+".join(re.escape(tok) for tok in s.split())

tags = []

def rep(old, new, tag):
    global text
    pat = ws(old)
    ms = list(re.finditer(pat, text))
    if len(ms) != 1:
        raise SystemExit("rep %s: %d matches for %r" % (tag, len(ms), old[:80]))
    m = ms[0]
    text = text[:m.start()] + new + text[m.end():]
    tags.append(tag)

def rep_block(start, end, new, tag):
    global text
    pat = ws(start) + r"\s+.*?\s+" + ws(end)
    ms = list(re.finditer(pat, text, re.S))
    if len(ms) != 1:
        raise SystemExit("rep_block %s: %d matches" % (tag, len(ms)))
    m = ms[0]
    text = text[:m.start()] + new + text[m.end():]
    tags.append(tag)

def after(old, add, tag):
    global text
    pat = ws(old)
    ms = list(re.finditer(pat, text))
    if len(ms) != 1:
        raise SystemExit("after %s: %d matches" % (tag, len(ms)))
    m = ms[0]
    text = text[:m.end()] + add + text[m.end():]
    tags.append(tag)

# A5-1 abstract block
abstract_new = r"""Linearised at a reference response, and with the two muons smeared
independently, the 19 usable anchor cells constrain the constant term of the
momentum resolution, $a_0$, to $0.12$--$0.17\%$ and its $p_T$ slope $b$ to
$1.7$--$1.9\%$ at two expansion points --- $b$ only through the three usable
cells above 40~GeV, which the trained model does not use. The widths fix only
$a_0^2+2\sigma_c^2$, where $\sigma_c$ is an event-level scale common to both
muons; with $\sigma_c$ bounded by the narrowest observed width, $a_0$ itself
lies between 0.14\% and 0.91\%. The azimuthal resolution is not measured:
its marginal uncertainty is several times its reference value at either
expansion point. Which cells are measured matters more than how many: the best
four, selected with knowledge of the Jacobian, come within a factor $1.13$ of
the 19-cell floor, and the median four are fifty times worse. With the same
width estimator, a five-parameter analytic family and a 20,574-parameter
network perform equally (16/20 and 15/20 held-out slices): with this
width-and-peak summary the extra capacity is not used."""
rep_block(
    "Linearised at a reference response, the 19 usable anchor cells constrain the momentum scale",
    "so the limit is information, not model capacity.",
    abstract_new, "A5-1")

# A5-2 common-mode paragraph after the 12-cell b sentence
cm_par = r""" These marginals assume that the two muons are smeared independently. An
event-level multiplicative scale $\sigma_c$ common to both muons adds
$\sigma_c^2$ to $(\sigma_m/m)^2$, while the constant term adds $a_0^2/2$, so the
widths fix only $a_0^2+2\sigma_c^2$. At $\theta_0$ the two are exactly
degenerate: adding $\sigma_c$ to the family gives the Fisher matrix a null
direction. At the fitted point only the $|\eta|$ slope separates them: with
$\sigma_c$ and the slope free, the $a_0$ marginal grows from $0.12\%$ to 2.6\%.
With $\sigma_c<0.64\%$
(Sec.~\ref{sec:discussion}), $a_0$ ranges from 0.14\% to
0.91\% at fixed total width, so $a_0$ itself is bounded rather than
measured, and the $0.17\%$ and $0.12\%$ above are the precision of the
combination."""
after(r"$b$ is constrained only to $12\%$ at $\theta_0$ and $10\%$ at the fitted point.",
      cm_par, "A5-2")

# A5-3 qualify no-null sentence
rep(r"(Fig.~\ref{fig:fisher}).",
    r"(Fig.~\ref{fig:fisher}); an event-level common scale would add one (see below).",
    "A5-3")

# A5-4 Discussion names and no independent validation
rep(r"a combination of momentum scale, momentum resolution and the two angular widths that the conditional mass spectra constrain",
    r"a combination of the constant and $p_T$-dependent resolution terms and the two angular widths that the conditional mass spectra constrain",
    "A5-4a")
rep(r"and the event-level common mode is bounded rather than measured.",
    r"""and the event-level common mode is bounded rather than measured; because it is
degenerate with $a_0$, $a_0$ is bounded too. No independent validation is
available in this ntuple: the precision figures of Sec.~\ref{sec:fisher} are
Fisher sensitivities conditional on the four-parameter family, and the
closure, which tests the response together with the truth construction, does
not validate them.""",
    "A5-4b")
rep(r"spectra the momentum terms are constrained and the azimuthal smearing is not measured.",
    r"spectra the resolution slope and the combination $a_0^2+2\sigma_c^2$ are constrained, while $a_0$ alone is only bounded and the azimuthal smearing is not measured.",
    "A5-4c")
rep(r"expensive if they are not: the best four anchor cells come within a factor",
    r"expensive if they are not: the best four anchor cells, chosen with knowledge of the Jacobian, come within a factor",
    "A5-4d")

# A5-5 oracle best-4
rep(r"errors the best four-cell subset is $4.62\times10^{-4}$",
    r"errors the best four-cell subset, an oracle choice over all 3876 subsets, is $4.62\times10^{-4}$",
    "A5-5a")
after(r"Which cells are used matters more than how many.",
      r""" The best four are the cells with $0<\overline{|\eta|}<0.6$, $3.5<\overline{p_T}<5$~GeV; $0<\overline{|\eta|}<0.6$, $40<\overline{p_T}<200$~GeV; $1.2<\overline{|\eta|}<1.8$, $8<\overline{p_T}<15$~GeV; and $1.8<\overline{|\eta|}<2.4$, $15<\overline{p_T}<40$~GeV.""",
      "A5-5b")
rep(r"the dashed line the best subset at each cell count",
    r"the dashed line the best (oracle) subset at each cell count",
    "A5-5c")

# A5-6 training residuals
after(r"on this summary, not that a five-parameter form is superior in every metric.",
      r"""

Neither model fits its own training cells to the anchor precision: with the
training estimator, the median absolute width residual on the 12 training
cells is 0.47\% for the network and 4.1\% for the family, against
a median anchor error of $0.35\%$.""",
      "A5-6")

# A5-7 early stopping wording
rep(r"""which is the checkpoint kept. There is no validation split and no early
stopping, so the curve is evidence of convergence rather than of
generalisation.""",
    r"""which is the checkpoint kept; keeping the minimum-loss step is a form of early
stopping on the training loss. There is no validation split, so the curve is
evidence of convergence rather than of generalisation.""",
    "A5-7a")
rep(r"validation split and no early stopping.",
    r"validation split; the kept checkpoint is the minimum-training-loss step (630 of 700).",
    "A5-7b")

# A5-8 appendix table and Methods pointer
snippet = SNIP.read_text(encoding="utf-8")
snippet = snippet.replace("% A4 anchor table fragment; not inserted into main.tex\n", "")
snippet = snippet.strip()
marker = r"\begin{thebibliography}{99}"
if text.count(marker) != 1:
    raise SystemExit("bibliography marker count %d" % text.count(marker))
block = "\\appendix\n\\section{Anchor table}\n\\label{app:anchors}\n\n" + snippet + "\n\n"
text = text.replace(marker, block + marker)
tags.append("A5-8a")
rep(r"defines every cell set used in the paper.",
    r"defines every cell set used in the paper. The per-cell $J/\psi$ anchors are listed in Table~\ref{tab:anchors}.",
    "A5-8b")

out = text.replace("\n", "\r\n")
MAIN.write_text(out, encoding="utf-8", newline="")

# checks
def count(pat):
    return len(re.findall(pat, text))

problems = []
expected = {"section": 8, "table": 5, "figure": 4, "equation": 4, "end": 1, "appendix": 1}
actual = {
    "section": count(r"\\section\{"),
    "table": count(r"\\begin\{table"),
    "figure": count(r"\\begin\{figure"),
    "equation": count(r"\\begin\{equation"),
    "end": count(r"\\end\{document\}"),
    "appendix": count(r"\\appendix"),
}
for k, v in expected.items():
    if actual[k] != v:
        problems.append("count %s expected %d got %d" % (k, v, actual[k]))

labels = set(re.findall(r"\\label\{([^}]+)\}", text))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text))
missing_refs = sorted(refs - labels)
if missing_refs:
    problems.append("missing labels: %s" % missing_refs)
cites = set()
for m in re.finditer(r"\\cite\{([^}]+)\}", text):
    cites.update(k.strip() for k in m.group(1).split(","))
bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
missing_cites = sorted(cites - bibitems)
if missing_cites:
    problems.append("missing bibitems: %s" % missing_cites)
for bad in ["the momentum scale to", "limit is information", "no early stopping"]:
    if bad in text:
        problems.append("banned string: %s" % bad)

print("tags:", ", ".join(tags))
print("counts:", actual)
print("refs", len(refs), "labels", len(labels), "cites", len(cites), "bibitems", len(bibitems))
if problems:
    print("PROBLEMS:")
    for p in problems:
        print(" -", p)
    raise SystemExit(1)
print("bytes", len(out.encode("utf-8")))
print("sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
print("KEEP")
