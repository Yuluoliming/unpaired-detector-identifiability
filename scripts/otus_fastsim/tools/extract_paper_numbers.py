#!/usr/bin/env python3.10
"""
Copied from dimuon_anchor/code/tools/extract_paper_numbers.py
  (C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/extract_paper_numbers.py)
  source sha256: e427bed34e0988ffec06d8152bd1dee5b5e3bfe590d492c9b8b543c39310bff7
Path handling is parameterised for this repository; the extraction logic is unchanged.

Extract every number occurrence from paper/main.tex.

Scope: between \begin{document} and \begin{thebibliography}, plus
\end{thebibliography} to \end{document}. Comments are removed first.
Arguments of label/ref/eqref/cite/includegraphics/url/href and the
environment name of \begin are masked so identifiers are not counted.

Output: docs/paper_numbers/occurrences.csv with
occ_id,line,section,subsection,env,text,value,context.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import unicodedata
from bisect import bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAPER = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus_fastsim") / "unit" / "fixtures" / "paper_snippet.tex"
PAPER = Path(os.environ.get("OTUS_FASTSIM_PAPER", str(DEFAULT_PAPER)))
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs") / "paper_numbers" / "occurrences.csv"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs") / "paper_numbers" / "extraction_summary.json"
POSMAP = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs") / "paper_numbers" / "occurrences_pos.json"

BODY_START = r"\begin{document}"
BIB_START = r"\begin{thebibliography}"
BIB_END = r"\end{thebibliography}"
BODY_END = r"\end{document}"

WORD_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "thousand": 1000, "million": 1000000, "twice": 2,
}
WORD_RE = re.compile(r"\b(" + "|".join(sorted(WORD_VALUES, key=len, reverse=True)) + r")\b", re.I)

SCI_RE = re.compile(
    r"(?<![\w.])[+\-\u2212]?(?:\d+(?:\.\d+)?|\.\d+)\s*\\times\s*10\s*\^\{?[+\-\u2212]?\d+\}?"
)
SCI10_RE = re.compile(r"(?<![\w.])10\s*\^\{?[+\-\u2212]?\d+\}?")
PLAIN_RE = re.compile(
    r"(?<![\w.^{])[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:\{,\}\d{3})+|\d+(?:\.\d+)?|\.\d+)(?![\w.^])"
)


def find_group(text: str, start: int, open_ch: str = "{", close_ch: str = "}") -> int | None:
    """Return index after the matching close, starting at an opening char."""
    if start >= len(text) or text[start] != open_ch:
        return None
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def skip_spaces(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def mask_comments(text: str) -> str:
    out = list(text)
    i = 0
    while i < len(text):
        if text[i] == "%":
            # count immediately preceding backslashes
            j = i - 1
            n = 0
            while j >= 0 and text[j] == "\\":
                n += 1
                j -= 1
            if n % 2 == 0:
                k = i
                while k < len(text) and text[k] != "\n":
                    out[k] = " "
                    k += 1
                i = k
                continue
        i += 1
    return "".join(out)


def mask_command_args(text: str) -> str:
    out = list(text)
    for m in re.finditer(r"\\([A-Za-z]+)\*?", text):
        name = m.group(1)
        i = m.end()
        if name == "begin":
            j = skip_spaces(text, i)
            if j < len(text) and text[j] == "[":
                k = find_group(text, j, "[", "]")
                if k:
                    for p in range(j, k):
                        if out[p] != "\n":
                            out[p] = " "
                    i = k
            j = skip_spaces(text, i)
            if j < len(text) and text[j] == "{":
                k = find_group(text, j)
                if k:
                    for p in range(j, k):
                        if out[p] != "\n":
                            out[p] = " "
            continue
        if name in {"label", "ref", "eqref", "cite", "url"}:
            j = skip_spaces(text, i)
            # optional arguments
            while j < len(text) and text[j] == "[":
                k = find_group(text, j, "[", "]")
                if not k:
                    break
                for p in range(j, k):
                    if out[p] != "\n":
                        out[p] = " "
                j = skip_spaces(text, k)
            if j < len(text) and text[j] == "{":
                k = find_group(text, j)
                if k:
                    for p in range(j, k):
                        if out[p] != "\n":
                            out[p] = " "
            continue
        if name == "includegraphics":
            j = skip_spaces(text, i)
            while j < len(text) and text[j] == "[":
                k = find_group(text, j, "[", "]")
                if not k:
                    break
                for p in range(j, k):
                    if out[p] != "\n":
                        out[p] = " "
                j = skip_spaces(text, k)
            if j < len(text) and text[j] == "{":
                k = find_group(text, j)
                if k:
                    for p in range(j, k):
                        if out[p] != "\n":
                            out[p] = " "
            continue
        if name == "href":
            j = skip_spaces(text, i)
            if j < len(text) and text[j] == "{":
                k = find_group(text, j)
                if k:
                    for p in range(j, k):
                        if out[p] != "\n":
                            out[p] = " "
            continue
    return "".join(out)


def spans_of(text: str, begin_pat: str, end_pat: str) -> list[tuple[int, int]]:
    spans = []
    for m in re.finditer(begin_pat, text):
        e = re.search(end_pat, text[m.end():])
        if not e:
            continue
        spans.append((m.start(), m.end() + e.end()))
    return spans


def inside(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in spans)


def section_entries(text: str) -> list[tuple[int, str, str]]:
    entries = []
    for m in re.finditer(r"\\(section|subsection)\*?\{", text):
        j = m.end() - 1
        k = find_group(text, j)
        if not k:
            continue
        title = text[j + 1:k - 1]
        title = re.sub(r"\s+", " ", title).strip()
        entries.append((m.start(), m.group(1), title))
    entries.sort()
    return entries


def parse_value(tok: str) -> float:
    s = tok.strip().replace("$", "")
    s = s.replace("\u2212", "-")
    s = s.replace("{,}", "").replace(",", "")
    m = re.fullmatch(r"([+\-]?(?:\d+(?:\.\d+)?|\.\d+))\\times10\^\{?([+\-]?\d+)\}?", s)
    if m:
        return float(m.group(1)) * (10.0 ** int(m.group(2)))
    m = re.fullmatch(r"10\^\{?([+\-]?\d+)\}?", s)
    if m:
        return 10.0 ** int(m.group(1))
    m = re.fullmatch(r"([+\-]?(?:\d+(?:\.\d+)?|\.\d+))", s)
    if m:
        return float(m.group(1))
    raise ValueError(f"cannot parse number token {tok!r}")


def collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def extract():
    path = Path(os.environ.get("OTUS_FASTSIM_PAPER", str(DEFAULT_PAPER)))
    raw = path.read_text(encoding="utf-8")
    text_c = mask_comments(raw)
    text = mask_command_args(text_c)

    b0 = text_c.index(BODY_START) + len(BODY_START)
    b1 = text_c.index(BIB_START)
    b2 = text_c.index(BIB_END) + len(BIB_END)
    b3 = text_c.index(BODY_END)
    ranges = [(b0, b1), (b2, b3)]

    abstract = spans_of(text_c, r"\\begin\{abstract\}", r"\\end\{abstract\}")
    captions = []
    for m in re.finditer(r"\\caption\{", text_c):
        j = m.end() - 1
        k = find_group(text_c, j)
        if k:
            captions.append((m.start(), k))
    tables = spans_of(text_c, r"\\begin\{table\*?\}", r"\\end\{table\*?\}")
    equations = []
    for env in ("equation", "equation\\*", "align", "align\\*"):
        equations += spans_of(text_c, r"\\begin\{" + env + r"\}", r"\\end\{" + env + r"\}")

    headings = section_entries(text_c)
    heading_pos = [h[0] for h in headings]

    line_starts = [0]
    for i, ch in enumerate(raw):
        if ch == "\n":
            line_starts.append(i + 1)

    def line_of(pos: int) -> int:
        return bisect_right(line_starts, pos)

    def env_of(pos: int) -> str:
        if inside(pos, abstract):
            return "abstract"
        if inside(pos, captions):
            return "caption"
        if inside(pos, equations):
            return "equation"
        if inside(pos, tables):
            return "table"
        return "body"

    def sec_of(pos: int) -> tuple[str, str]:
        idx = bisect_right(heading_pos, pos) - 1
        if idx < 0:
            return ("Abstract" if inside(pos, abstract) else "Preamble"), ""
        sec = ""
        sub = ""
        for p, level, title in headings[: idx + 1]:
            if level == "section":
                sec = title
                sub = ""
            else:
                sub = title
        if inside(pos, abstract):
            return "Abstract", ""
        return sec, sub

    # collect numeric tokens
    tokens = []  # (start, end, text, value, kind)
    sci_spans = []
    for m in SCI_RE.finditer(text):
        tok = m.group(0)
        try:
            val = parse_value(re.sub(r"\s+", "", tok))
        except ValueError:
            continue
        tokens.append((m.start(), m.end(), re.sub(r"\s+", "", tok), val, "scientific"))
        sci_spans.append((m.start(), m.end()))
    for m in SCI10_RE.finditer(text):
        if any(a <= m.start() < b for a, b in sci_spans):
            continue
        tok = re.sub(r"\s+", "", m.group(0))
        try:
            val = parse_value(tok)
        except ValueError:
            continue
        tokens.append((m.start(), m.end(), tok, val, "scientific"))
        sci_spans.append((m.start(), m.end()))
    for m in PLAIN_RE.finditer(text):
        if any(a <= m.start() < b for a, b in sci_spans):
            continue
        tok = m.group(0)
        start = m.start()
        # A hyphen that continues a range (3.10--9.46, 40--200) is not a sign.
        if tok[:1] in "-\u2212" and start > 0 and text[start - 1] in "-\u2212":
            tok = tok[1:]
            start += 1
        # A comma inside a parenthesised tuple is a separator, not a thousands mark.
        if re.fullmatch(r"\d{1,3},\d{3}", tok):
            prev_ch = text[start - 1] if start > 0 else ""
            next_ch = text[m.end()] if m.end() < len(text) else ""
            if prev_ch in "(," and next_ch in ",)":
                a, b = tok.split(",")
                try:
                    tokens.append((start, start + len(a), a, float(a), "plain"))
                    tokens.append((start + len(a) + 1, m.end(), b, float(b), "plain"))
                except ValueError:
                    pass
                continue
        try:
            val = parse_value(tok)
        except ValueError:
            continue
        tokens.append((start, m.end(), tok, val, "plain"))
    for m in WORD_RE.finditer(text):
        # skip word if it lies inside a numeric token span (cannot normally happen)
        if any(a <= m.start() < b for a, b in [(t[0], t[1]) for t in tokens]):
            continue
        word = m.group(0)
        tokens.append((m.start(), m.end(), word, WORD_VALUES[word.lower()], "word"))

    tokens.sort(key=lambda t: (t[0], -(t[1] - t[0])))

    # keep only in-scope tokens
    kept = []
    for t in tokens:
        if not any(a <= t[0] < b for a, b in ranges):
            continue
        kept.append(t)

    # drop overlaps: scientific wins over plain; plain wins over word
    kept.sort(key=lambda t: (t[0], 0 if t[4] == "scientific" else 1 if t[4] == "plain" else 2, -(t[1] - t[0])))
    final = []
    last_end = -1
    for t in kept:
        if t[0] < last_end:
            continue
        final.append(t)
        last_end = t[1]

    rows = []
    posmap = {}
    for n, (pos, end, tok, val, kind) in enumerate(final, start=1):
        env = env_of(pos)
        sec, sub = sec_of(pos)
        lo = max(0, pos - 140)
        hi = min(len(text), end + 140)
        ctx = collapse(text[lo:hi])
        # reduce to about 60 chars each side around the token
        p = ctx.find(tok)
        if p >= 0:
            left = ctx[max(0, p - 60):p]
            right = ctx[p + len(tok):p + len(tok) + 60]
            ctx = (("..." if p > 60 else "") + left + tok + right + ("..." if p + len(tok) + 60 < len(ctx) else ""))
        oid = f"occ_{n:04d}"
        posmap[oid] = pos
        rows.append({
            "occ_id": oid,
            "line": line_of(pos),
            "section": sec,
            "subsection": sub,
            "env": env,
            "text": tok,
            "value": val,
            "context": ctx,
        })

    from collections import Counter
    env_counts = Counter(r["env"] for r in rows)
    sec_counts = Counter(r["section"] for r in rows)
    summary = {
        "paper": "paper/main.tex",
        "sha256": __import__("hashlib").sha256(PAPER.read_bytes()).hexdigest(),
        "bytes": PAPER.stat().st_size,
        "n_occurrences": len(rows),
        "env_counts": dict(env_counts),
        "section_counts": dict(sec_counts),
        "n_scientific": sum(1 for t in final if t[4] == "scientific"),
        "n_plain": sum(1 for t in final if t[4] == "plain"),
        "n_word": sum(1 for t in final if t[4] == "word"),
    }
    return rows, posmap, summary


def write_outputs(rows, posmap, summary):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    v1 = OUT.with_suffix(".v1.csv")
    if OUT.exists() and not v1.exists():
        OUT.replace(v1)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["occ_id", "line", "section", "subsection", "env", "text", "value", "context"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    POSMAP.write_text(json.dumps(posmap, ensure_ascii=False, indent=0), encoding="utf-8")
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    rows, posmap, summary = extract()
    write_outputs(rows, posmap, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())