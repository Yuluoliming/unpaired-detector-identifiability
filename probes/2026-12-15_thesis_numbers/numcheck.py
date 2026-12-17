# -*- coding: utf-8 -*-
"""Check numbers printed in paper/thesis/thesis_draft.tex against stored artifacts, rounded once from the raw value.

Two kinds of entry:

  num("text with one number in double square brackets, e.g. scale is $[[0.983]]\\pm", value, "file -> field")
      The text (without the brackets) must occur exactly once in the thesis; runs of white space count as one blank.
      `value` is the raw number in the unit that is printed (divide by 1e-3 when the text says \\times10^{-3}).

  row("start of a table row", [v1, v2, ...], "file -> field", occurrence=0)
      Takes the numbers of that row in the order in which they are printed and compares them one by one.
      None skips a number that has no raw value (give the reason in the source string).

A number passes when the raw value, rounded to the decimals that are printed, gives the printed number.
`atleast`/`atmost`: for "at most 0.46", "below 4" and the like pass mode="max" (value <= printed, and printed is
the next value up at the printed precision) or mode="below"/"above" (a plain inequality).
"""
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX_PATH = ROOT / "paper/thesis/thesis_draft.tex"
RAW = TEX_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
# white space collapsed, with a map back to the raw position
_idx, _out, _prev = [], [], False
for _i, _c in enumerate(RAW):
    if _c.isspace():
        if not _prev:
            _out.append(" "); _idx.append(_i)
        _prev = True
    else:
        _out.append(_c); _idx.append(_i); _prev = False
TEX = "".join(_out)

NUM = re.compile(r"(?<![A-Za-z0-9_.])[+-]?\d(?:[\d]|\{,\}\d|,\d{3}(?!\d))*(?:\.\d+)?")
ENTRIES = []


def R(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _parse(s):
    t = s.replace("{,}", "").replace(",", "").replace("$", "").strip()
    d = Decimal(t)
    return d, max(0, -d.as_tuple().exponent)


def rounds_to(value, printed):
    d, nd = _parse(printed)
    q = Decimal(1).scaleb(-nd)
    return Decimal(repr(float(value))).quantize(q, rounding=ROUND_HALF_UP) == d


def _judge(value, printed, mode):
    d, nd = _parse(printed)
    step = Decimal(1).scaleb(-nd)
    v = Decimal(repr(float(value)))
    if mode == "round":
        return rounds_to(value, printed)
    if mode == "max":                      # "at most": printed is the value rounded up, or rounded, and not smaller than value - half a step
        return v <= d + step / 2 and d - v < step
    if mode == "below":
        return v < d
    if mode == "above":
        return v > d
    raise ValueError(mode)


def _add(kind, a, b, printed, value, source, mode):
    ok = value is not None and _judge(value, printed, mode)
    d, nd = _parse(printed)
    caught = None
    if mode == "round" and value is not None:
        caught = not rounds_to(float(value) + 1.01 * 10.0 ** (-nd), printed)
    ENTRIES.append(dict(kind=kind, start=_idx[a], end=_idx[b - 1] + 1, line=RAW.count("\n", 0, _idx[a]) + 1,
                        printed=printed, value=None if value is None else float(value), source=source, mode=mode, ok=ok, shifted_caught=caught))


def num(text, value, source, mode="round"):
    t = re.sub(r"\s+", " ", text)
    i, j = t.index("[["), t.index("]]")
    printed = t[i + 2:j]
    plain = t[:i] + printed + t[j + 2:]
    n = TEX.count(plain)
    if n != 1:
        ENTRIES.append(dict(kind="num", start=None, line=None, printed=printed, value=None if value is None else float(value), source=source, mode=mode,
                            ok=False, shifted_caught=None, problem="text occurs %d times: %s" % (n, plain[:90])))
        return
    p = TEX.index(plain) + i
    _add("num", p, p + len(printed), printed, value, source, mode)


def row(start, values, source, occurrence=0, mode="round"):
    s = re.sub(r"\s+", " ", start)
    hits = [m.start() for m in re.finditer(re.escape(s), TEX)]
    if len(hits) <= occurrence:
        ENTRIES.append(dict(kind="row", start=None, line=None, printed=s, value=None, source=source, mode=mode, ok=False, shifted_caught=None,
                            problem="row start occurs %d times" % len(hits)))
        return
    a = hits[occurrence] + len(s)
    b = TEX.index("\\\\", a)
    cells = TEX[a:b]
    # exponents and powers are not numbers of their own
    masked = re.sub(r"10\^\{?-?\d+\}?", lambda m: " " * len(m.group()), cells)
    masked = re.sub(r"\\[A-Za-z]+\{[a-z]+:[^}]*\}", lambda m: " " * len(m.group()), masked)
    masked = re.sub(r"\\[A-Za-z]+", lambda m: " " * len(m.group()), masked)
    toks = list(NUM.finditer(masked))
    if len(toks) != len(values):
        ENTRIES.append(dict(kind="row", start=None, line=None, printed=s, value=None, source=source, mode=mode, ok=False, shifted_caught=None,
                            problem="%d numbers printed, %d values given: %s" % (len(toks), len(values), [t.group() for t in toks])))
        return
    for t, v in zip(toks, values):
        if v is None:
            continue
        _add("row", a + t.start(), a + t.end(), t.group(), v, source, mode)


def uncovered():
    """Numbers of the text that no entry covers, by line; references, dates, options and the bibliography are left out."""
    end = RAW.index("\\begin{thebibliography}")
    body = RAW[:end]
    start = body.index("\\begin{document}")
    mask = body
    for pat in (r"%[^\n]*", r"\\(?:ref|label|cite|includegraphics|path|texttt|bibitem|setlength|vspace|begin|end|multicolumn|cmidrule|addcontentsline|markboth)\*?(?:\([^)]*\))?(?:\[[^\]]*\])?\{[^}]*\}(?:\{[^}]*\})?(?:\{[^}]*\})?",
                r"10\^\{?-?\d+\}?", r"\d+(?:\.\d+)?\\linewidth", r"p\{[\d.]+cm\}",
                r"\\(?:pm|times|approx|le|ge|sqrt|to|cdot)(?![A-Za-z])",
                r"\b\d{1,2}(?: and \d{1,2}| to \d{1,2})? (?:September|October|November|December|Nov|Dec)\b"):
        mask = re.sub(pat, lambda m: re.sub(r"\S", " ", m.group()), mask)
    spans = sorted((e["start"], e["end"]) for e in ENTRIES if e.get("start") is not None)
    out = []
    for m in NUM.finditer(mask, start):
        if any(a <= m.start() < b for a, b in spans):
            continue
        out.append((RAW.count("\n", 0, m.start()) + 1, m.group(), m.start()))
    return out
