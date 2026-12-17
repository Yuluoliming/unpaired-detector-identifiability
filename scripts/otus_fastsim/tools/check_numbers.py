"""Check paper numbers against docs/paper_numbers/number_map.yaml.

Copied from dimuon_anchor/code/tools/check_paper_numbers.py
  (C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py)
  source sha256: f752f4ed51df567d709a4462bb05770989a45848cb829103257b7e5ec62151ba
Path handling is parameterised for this repository; the checking logic is unchanged.

The map has two blocks:
  quantities: id -> {category, description, source, expr, ...}
  occurrences: list of {quantity, anchor, text, nth, round, section}

Anchors are literal substrings of the checked LaTeX file after whitespace collapse.
The checker recomputes each quantity from its declared source (or expression),
locates every occurrence, and compares the printed token to the computed value.
It also checks coverage of every occurrence extracted by extract_paper_numbers.

Exit 1 if any MISMATCH, STALE_ANCHOR or SOURCE_ERROR is present.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import yaml

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

ROOT = Path(__file__).resolve().parents[2]
PAPER_NUMBERS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs") / "paper_numbers"
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from extract_paper_numbers import extract, write_outputs  # noqa: E402

GENERATORS = PAPER_NUMBERS / "GENERATORS.yaml"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAPER = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus_fastsim") / "unit" / "fixtures" / "paper_snippet.tex"
PAPER = Path(os.environ.get("OTUS_FASTSIM_PAPER", str(DEFAULT_PAPER)))
DEFAULT_MAP = PAPER_NUMBERS / "number_map.yaml"
OUT_DIR = PAPER_NUMBERS
DEFAULT_JSON = OUT_DIR / "check_result.json"
DEFAULT_MD = OUT_DIR / "check_report.md"
OCC_CSV = OUT_DIR / "occurrences.csv"
OCC_POS = OUT_DIR / "occurrences_pos.json"

DATA_ENV = os.environ.get("DIMUON_ANCHOR_DATA")
DATA_ROOT = Path(DATA_ENV) if DATA_ENV else None


def _rel(path: Path, base: Path) -> str:
    """Path relative to base when possible, otherwise the absolute path."""
    try:
        return str(Path(path).resolve().relative_to(Path(base).resolve()))
    except ValueError:
        return str(path)


def _source_path(rel: str) -> Path:
    """Resolve a declared source file.

    Result JSONs and the manuscript live under ROOT. Arrays stored outside the
    repository (npz under work/) are read from DIMUON_ANCHOR_DATA, with the
    leading work/ removed when that directory is the Zenodo data directory.
    """
    rel = str(rel).replace(chr(92), "/")
    if DATA_ROOT is not None and rel.startswith("work/") and rel.endswith(".npz"):
        return DATA_ROOT / rel[len("work/"):]
    return ROOT / rel

STATUSES = [
    "OK", "MISMATCH", "UNSOURCED", "STRUCTURAL", "UNMAPPED",
    "STALE_ANCHOR", "SOURCE_ERROR",
]

WORD_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "million": 1000000, "twice": 2,
}


def collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def collapse_with_map(text: str):
    out = []
    idx = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            j = i
            while j < len(text) and text[j].isspace():
                j += 1
            out.append(" ")
            idx.append(i)
            i = j
        else:
            out.append(text[i])
            idx.append(i)
            i += 1
    return "".join(out), idx


def parse_value(tok: str) -> float:
    s = tok.strip().replace("$", "").replace(" ", "")
    s = s.replace("\u2212", "-").replace("{,}", "").replace(",", "")
    if s.lower() in WORD_VALUES:
        return float(WORD_VALUES[s.lower()])
    m = re.fullmatch(r"([+\-]?(?:\d+(?:\.\d+)?|\.\d+))\\times10\^\{?([+\-]?\d+)\}?", s)
    if m:
        return float(m.group(1)) * (10.0 ** int(m.group(2)))
    m = re.fullmatch(r"10\^\{?([+\-]?\d+)\}?", s)
    if m:
        return 10.0 ** int(m.group(1))
    m = re.fullmatch(r"([+\-]?(?:\d+(?:\.\d+)?|\.\d+))", s)
    if m:
        return float(m.group(1))
    raise ValueError("cannot parse number token %r" % tok)


def paper_rounding(tok: str):
    """Return (mode, n) implied by the printed token."""
    s = tok.strip().replace("$", "").replace(" ", "")
    if "\\times10^" in s or s.startswith("10^"):
        mant = s.split("\\times10^")[0]
        if mant.startswith("10^"):
            return ("sig", 1)
        if "." in mant:
            frac = mant.split(".")[1]
            return ("sig", len(mant.replace(".", "").replace("-", "").lstrip("0")))
        return ("sig", len(mant.replace("-", "").lstrip("0")) or 1)
    s = s.replace("{,}", "").replace(",", "")
    if "." in s:
        return ("dec", len(s.split(".")[1]))
    return ("dec", 0)


def round_sig(x: float, sig: int) -> float:
    if x == 0 or not math.isfinite(x):
        return x
    d = math.ceil(math.log10(abs(x)))
    return round(x, sig - d)


def compare(computed: float, paper: float, tok: str, mode: str, tol_rel=None, reason=None):
    if mode == "auto":
        kind, n = paper_rounding(tok)
        if kind == "sig":
            a = round_sig(computed, n)
            b = round_sig(paper, n)
        else:
            a = round(computed, n)
            b = round(paper, n)
    elif mode == "int":
        a = round(computed)
        b = round(paper)
    elif mode == "exact":
        a = computed
        b = paper
    elif mode.startswith("sig"):
        n = int(mode[3:])
        a = round_sig(computed, n)
        b = round_sig(paper, n)
    elif mode == "tol_rel":
        t = 1e-6 if tol_rel is None else float(tol_rel)
        return (abs(computed - paper) / max(abs(paper), 1e-300) <= t, computed, paper)
    elif mode in ("le", "lt", "ge", "gt"):
        if not reason:
            raise ValueError("round mode %s requires reason" % mode)
        if mode == "le":
            ok = computed <= paper
        elif mode == "lt":
            ok = computed < paper
        elif mode == "ge":
            ok = computed >= paper
        else:
            ok = computed > paper
        return (ok, computed, paper)
    else:
        raise ValueError("unknown round mode %r" % mode)
    return (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-300), a, b)


class CycleError(Exception):
    pass


class SourceError(Exception):
    pass


class Checker:
    def __init__(self, map_path: Path):
        self.map_path = map_path
        self.spec = yaml.safe_load(map_path.read_text(encoding="utf-8"))
        self.quantities = self.spec.get("quantities") or {}
        self.occurrences = self.spec.get("occurrences") or []
        self.raw = PAPER.read_text(encoding="utf-8")
        self.collapsed, self.idx = collapse_with_map(self.raw)
        self.cache = {}
        self.stack = []
        self.generators = {}
        if GENERATORS.exists():
            gspec = yaml.safe_load(GENERATORS.read_text(encoding="utf-8")) or {}
            self.generators = gspec.get("files") or gspec
        self.occ_rows, self.occ_pos, self.extraction_summary = extract()
        write_outputs(self.occ_rows, self.occ_pos, self.extraction_summary)

    # ---- sources ----
    def _json_value(self, src):
        p = _source_path(src["file"])
        if not p.exists():
            raise SourceError("json file missing: %s" % p)
        cur = json.loads(p.read_text(encoding="utf-8"))
        for key in src.get("path", []):
            try:
                cur = cur[key]
            except Exception as e:
                raise SourceError("json path %r failed in %s: %s" % (src.get("path"), p, e))
        if "where" in src:
            if not isinstance(cur, list):
                raise SourceError("where on non-list")
            want = src["where"]
            cur = [x for x in cur if isinstance(x, dict) and all(x.get(k) == v for k, v in want.items())]
        if src.get("count"):
            return len(cur)
        if src.get("length"):
            return len(cur)
        return cur

    def _npz_value(self, src):
        if np is None:
            raise SourceError("numpy unavailable")
        p = _source_path(src["file"])
        if not p.exists():
            raise SourceError("npz file missing: %s (set DIMUON_ANCHOR_DATA)" % p)
        with np.load(p, allow_pickle=True) as z:
            cur = z[src["array"]]
            for i in src.get("index", []):
                cur = cur[i]
        return cur

    def _csv_value(self, src):
        p = _source_path(src["file"])
        if not p.exists():
            raise SourceError("csv file missing: %s" % p)
        want = src.get("row", {})
        with p.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if all(str(row.get(k)) == str(v) for k, v in want.items()):
                    return row[src["column"]]
        raise SourceError("csv row not found: %r" % want)

    def _text_value(self, src):
        p = _source_path(src["file"])
        if not p.exists():
            raise SourceError("text file missing: %s" % p)
        text = p.read_text(encoding="utf-8", errors="replace")
        ms = list(re.finditer(src["pattern"], text, flags=src.get("flags", 0)))
        if not ms:
            raise SourceError("pattern not found in %s" % p)
        if src.get("unique", False) and len(ms) != 1:
            raise SourceError("pattern matched %d times in %s" % (len(ms), p))
        m = ms[int(src.get("match", 0))]
        g = int(src.get("group", 1))
        return m.group(g)

    def _check_source_path(self, src):
        rel = str(src.get("file", "")).replace("\\", "/")
        if not rel.startswith("docs/paper_numbers/"):
            return
        name = Path(rel).name.lower()
        if not rel.endswith(".json"):
            raise SourceError("self-reference must be generated JSON: %s" % rel)
        for bad in ("status", "report", "check_report", "check_result"):
            if bad in name:
                raise SourceError("forbidden self-reference source: %s" % rel)
        entry = self.generators.get(rel)
        if not entry:
            raise SourceError("derived JSON not registered in GENERATORS.yaml: %s" % rel)
        script = entry.get("script") if isinstance(entry, dict) else entry
        if not script:
            raise SourceError("generator script missing for %s: %r" % (rel, script))
        name = Path(str(script)).name
        if not ((ROOT / str(script)).exists() or (PAPER_NUMBERS / name).exists()):
            raise SourceError("generator script missing for %s: %r" % (rel, script))

    def source_value(self, src):
        if not src:
            raise SourceError("no source")
        if src.get("file"):
            self._check_source_path(src)
        kind = src.get("kind")
        if kind == "json":
            return self._json_value(src)
        if kind == "npz":
            return self._npz_value(src)
        if kind == "csv":
            return self._csv_value(src)
        if kind == "text":
            return self._text_value(src)
        if kind in ("citation", "constant"):
            if "value" in src:
                return src["value"]
            raise SourceError("citation/constant without value")
        if kind == "unsourced":
            raise SourceError("marked unsourced")
        raise SourceError("unknown source kind %r" % kind)

    # ---- quantities ----
    def q(self, qid):
        if qid in self.cache:
            return self.cache[qid]
        if qid in self.stack:
            raise CycleError("cycle: %s" % " -> ".join(self.stack + [qid]))
        spec = self.quantities.get(qid)
        if spec is None:
            raise SourceError("quantity %r not in map" % qid)
        self.stack.append(qid)
        try:
            cat = spec.get("category")
            if cat == "structural":
                val = None
            elif "expr" in spec and spec["expr"]:
                outer = self
                class Q:
                    def __getitem__(self, key):
                        return outer.q(key)
                env = {"q": Q(), "np": np, "math": math, "len": len, "sum": sum, "min": min, "max": max, "abs": abs, "float": float, "int": int, "str": str}
                if spec.get("source"):
                    # spec: v is the value read from this quantity's own source
                    v = self.source_value(spec["source"])
                    if isinstance(v, str):
                        try:
                            v = float(v.replace(",", ""))
                        except ValueError:
                            pass
                    env["v"] = v
                val = eval(spec["expr"], {"__builtins__": {}, **env}, env)
            else:
                val = self.source_value(spec.get("source"))
            self.cache[qid] = val
            return val
        finally:
            self.stack.pop()

    # ---- occurrence check ----
    def find_anchor(self, anchor):
        a = collapse(anchor)
        n = self.collapsed.count(a)
        if n != 1:
            return None, None, n
        s = self.collapsed.find(a)
        return s, a, n

    def check_one(self, occ):
        qid = occ.get("quantity")
        anchor = occ.get("anchor", "")
        text = occ.get("text", "")
        nth = int(occ.get("nth", 1))
        mode = occ.get("round", "auto")
        rec = {
            "quantity": qid, "text": text, "anchor_len": len(anchor),
            "nth": nth, "round": mode, "section": occ.get("section", ""),
            "status": None, "computed": None, "paper": None,
            "rounded_computed": None, "rounded_paper": None,
            "line": None, "detail": "",
        }
        if qid not in self.quantities:
            rec["status"] = "UNMAPPED"
            rec["detail"] = "quantity not in quantities block"
            return rec, None
        spec = self.quantities[qid]
        cat = spec.get("category")
        if cat == "structural":
            rec["status"] = "STRUCTURAL"
            rec["detail"] = spec.get("reason", "")
        elif (spec.get("source") or {}).get("kind") == "unsourced":
            rec["status"] = "UNSOURCED"
            rec["detail"] = spec.get("reason", spec.get("description", ""))
        else:
            try:
                val = self.q(qid)
                if isinstance(val, (list, tuple)):
                    val = val[0]
                rec["computed"] = float(val)
            except SourceError as e:
                rec["status"] = "SOURCE_ERROR"
                rec["detail"] = str(e)
            except CycleError as e:
                rec["status"] = "SOURCE_ERROR"
                rec["detail"] = str(e)
            except Exception as e:
                rec["status"] = "SOURCE_ERROR"
                rec["detail"] = "%s: %s" % (type(e).__name__, e)
        s, a, n = self.find_anchor(anchor)
        if n != 1:
            rec["status"] = "STALE_ANCHOR"
            rec["detail"] = "anchor matches %d times" % n
            return rec, None
        rec["line"] = self.raw.count("\n", 0, self.idx[s]) + 1
        # locate the nth text inside the anchor
        pos = -1
        start = 0
        for _ in range(nth):
            pos = a.find(text, start)
            if pos < 0:
                break
            start = pos + 1
        if pos < 0:
            rec["status"] = "STALE_ANCHOR"
            rec["detail"] = "text %r not found %d times in anchor" % (text, nth)
            return rec, None
        orig_start = self.idx[s + pos]
        orig_end = self.idx[s + pos + len(text) - 1] + 1
        rec["orig_span"] = [orig_start, orig_end]
        if rec["status"] in ("SOURCE_ERROR", "STRUCTURAL", "UNSOURCED"):
            return rec, rec.get("orig_span")
        if mode in ("le", "lt", "ge", "gt") and not occ.get("reason"):
            rec["status"] = "SOURCE_ERROR"
            rec["detail"] = "round mode %s requires reason" % mode
            return rec, rec.get("orig_span")
        try:
            paper = parse_value(text)
            rec["paper"] = paper
        except ValueError as e:
            rec["status"] = "STALE_ANCHOR"
            rec["detail"] = "paper token unparsable: %s" % e
            return rec, rec.get("orig_span")
        try:
            ok, a1, b1 = compare(rec["computed"], paper, text, mode, occ.get("tol_rel"), occ.get("reason"))
            rec["rounded_computed"] = a1
            rec["rounded_paper"] = b1
            if ok:
                rec["status"] = "OK"
            else:
                rec["status"] = "MISMATCH"
                rec["detail"] = "computed %.12g vs paper %.12g under %s" % (rec["computed"], paper, mode)
        except Exception as e:
            rec["status"] = "SOURCE_ERROR"
            rec["detail"] = "compare failed: %s" % e
        return rec, rec.get("orig_span")

    def coverage(self, results):
        rows = self.occ_rows
        spans = [rec["orig_span"] for rec in results if rec.get("orig_span")]
        covered = set()
        for r in rows:
            p = int(self.occ_pos.get(r["occ_id"], -1))
            if any(a <= p < b for a, b in spans):
                covered.add(r["occ_id"])
        unmapped = []
        for r in rows:
            if r["occ_id"] not in covered:
                unmapped.append({
                    "occ_id": r["occ_id"], "line": int(r["line"]),
                    "section": r["section"], "env": r["env"],
                    "text": r["text"], "paper": r["value"],
                    "status": "UNMAPPED",
                })
        return rows, unmapped

    def run(self):
        results = []
        for occ in self.occurrences:
            rec, _ = self.check_one(occ)
            results.append(rec)
        rows, unmapped = self.coverage(results)
        counts = {s: 0 for s in STATUSES}
        for rec in results:
            counts[rec["status"]] += 1
        counts["UNMAPPED"] += len(unmapped)
        # same quantity, different printed values among OK occurrences
        groups = {}
        for rec in results:
            if rec["status"] == "OK" and rec.get("paper") is not None:
                groups.setdefault(rec["quantity"], []).append(rec)
        same_q_diff = []
        for qid, recs in groups.items():
            vals = sorted({round(r["paper"], 12) for r in recs})
            if len(vals) > 1:
                same_q_diff.append({
                    "quantity": qid,
                    "paper_values": vals,
                    "occurrences": [
                        {"line": r["line"], "text": r["text"], "paper": r["paper"]}
                        for r in recs
                    ],
                })
        out = {
            "paper": _rel(PAPER, ROOT),
            "paper_sha256": __import__("hashlib").sha256(PAPER.read_bytes()).hexdigest(),
            "map": _rel(self.map_path, ROOT),
            "map_sha256": __import__("hashlib").sha256(self.map_path.read_bytes()).hexdigest(),
            "n1_occurrences": len(self.occ_rows),
            "n_map_occurrences": len(results),
            "n_quantities": len(self.quantities),
            "counts": counts,
            "results": results,
            "unmapped": unmapped,
            "same_quantity_different_values": same_q_diff,
        }
        return out


def write_md(res, path: Path):
    c = res["counts"]
    lines = []
    lines.append("# Paper number check")
    lines.append("")
    lines.append("- paper: \`%s\` sha256 \`%s\`" % (res["paper"], res["paper_sha256"][:16]))
    lines.append("- map: \`%s\` sha256 \`%s\`" % (res["map"], res["map_sha256"][:16]))
    lines.append("- N1 occurrences: %d" % res["n1_occurrences"])
    lines.append("- map occurrences: %d" % res["n_map_occurrences"])
    lines.append("- quantities: %d" % res["n_quantities"])
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    lines.append("| status | count |")
    lines.append("|---|---:|")
    for s in STATUSES:
        lines.append("| %s | %d |" % (s, c.get(s, 0)))
    lines.append("")
    lines.append("## Same quantity, different printed values")
    lines.append("")
    if not res["same_quantity_different_values"]:
        lines.append("None.")
    else:
        for g in res["same_quantity_different_values"]:
            lines.append("- \`%s\`: %s" % (g["quantity"], g["paper_values"]))
            for o in g["occurrences"][:6]:
                lines.append("  - line %s: \`%s\`" % (o["line"], o["text"]))
    lines.append("")
    for status in ["MISMATCH", "STALE_ANCHOR", "SOURCE_ERROR", "UNSOURCED", "UNMAPPED"]:
        recs = [r for r in res["results"] if r["status"] == status]
        if status == "UNMAPPED":
            recs = res["unmapped"]
        if not recs:
            continue
        lines.append("## %s (%d)" % (status, len(recs)))
        lines.append("")
        lines.append("| line | text | quantity | computed | paper | detail |")
        lines.append("|---:|---|---|---:|---:|---|")
        for r in recs[:40]:
            comp = "" if r.get("computed") is None else ("%.10g" % r["computed"])
            pap = "" if r.get("paper") is None else ("%.10g" % float(r["paper"]))
            lines.append("| %s | \`%s\` | \`%s\` | %s | %s | %s |" % (
                r.get("line", ""), r.get("text", ""), r.get("quantity", ""),
                comp, pap, str(r.get("detail", "")).replace("|", "/")))
        if len(recs) > 40:
            lines.append("")
            lines.append("(%d more not listed)" % (len(recs) - 40))
        lines.append("")
    lines.append("## OK")
    lines.append("")
    lines.append("First 20 of %d:" % c.get("OK", 0))
    lines.append("")
    lines.append("| line | text | quantity | computed |")
    lines.append("|---:|---|---|---:|")
    for r in [x for x in res["results"] if x["status"] == "OK"][:20]:
        lines.append("| %s | \`%s\` | \`%s\` | %.10g |" % (
            r["line"], r["text"], r["quantity"], r["computed"]))
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=str(DEFAULT_MAP))
    ap.add_argument("--json", default=str(DEFAULT_JSON))
    ap.add_argument("--md", default=str(DEFAULT_MD))
    ap.add_argument("--paper", default=None, help="LaTeX file to check (default: fixture snippet)")
    args = ap.parse_args(argv)
    global PAPER
    if args.paper:
        PAPER = Path(args.paper)
        os.environ["OTUS_FASTSIM_PAPER"] = str(PAPER)
    if not PAPER.exists():
        print("paper source not found: %s" % PAPER)
        print("build the export with --include-manuscript, or set DIMUON_ANCHOR_PAPER")
        return 2
    chk = Checker(Path(args.map))
    res = chk.run()
    Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    write_md(res, Path(args.md))
    c = res["counts"]
    print(json.dumps({k: c.get(k, 0) for k in STATUSES}, ensure_ascii=False))
    bad = c.get("MISMATCH", 0) + c.get("STALE_ANCHOR", 0) + c.get("SOURCE_ERROR", 0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())