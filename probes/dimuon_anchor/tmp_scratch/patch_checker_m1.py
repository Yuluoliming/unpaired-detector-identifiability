# -*- coding: utf-8 -*-
from pathlib import Path
import shutil
src=Path('code/tools/check_paper_numbers.py')
bak=Path('code/tools/check_paper_numbers.py.bak_m1')
if not bak.exists(): shutil.copyfile(src,bak)
s=src.read_text(encoding='utf-8')
# imports
old='''import yaml

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

ROOT = Path(__file__).resolve().parents[2]
'''
new='''import yaml

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from extract_paper_numbers import extract, write_outputs  # noqa: E402

GENERATORS = ROOT / "docs" / "paper_numbers" / "GENERATORS.yaml"
'''
assert s.count(old)==1
s=s.replace(old,new)
# init
old='''        self.cache = {}
        self.stack = []
        self.occ_pos = json.loads(OCC_POS.read_text(encoding="utf-8"))
'''
new='''        self.cache = {}
        self.stack = []
        self.generators = {}
        if GENERATORS.exists():
            gspec = yaml.safe_load(GENERATORS.read_text(encoding="utf-8")) or {}
            self.generators = gspec.get("files") or gspec
        self.occ_rows, self.occ_pos, self.extraction_summary = extract()
        write_outputs(self.occ_rows, self.occ_pos, self.extraction_summary)
'''
assert s.count(old)==1
s=s.replace(old,new)
# source validation + compare signature
old='''def compare(computed: float, paper: float, tok: str, mode: str, tol_rel=None):
'''
new='''def compare(computed: float, paper: float, tok: str, mode: str, tol_rel=None, reason=None):
'''
assert s.count(old)==1
s=s.replace(old,new)
old='''    elif mode == "tol_rel":
        t = 1e-6 if tol_rel is None else float(tol_rel)
        return (abs(computed - paper) / max(abs(paper), 1e-300) <= t, computed, paper)
    else:
'''
new='''    elif mode == "tol_rel":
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
'''
assert s.count(old)==1
s=s.replace(old,new)
# add validation method before source_value
old='''    def source_value(self, src):
        if not src:
            raise SourceError("no source")
        kind = src.get("kind")
'''
new='''    def _check_source_path(self, src):
        rel = str(src.get("file", "")).replace("\\\\", "/")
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
        if not script or not (ROOT / str(script)).exists():
            raise SourceError("generator script missing for %s: %r" % (rel, script))

    def source_value(self, src):
        if not src:
            raise SourceError("no source")
        if src.get("file"):
            self._check_source_path(src)
        kind = src.get("kind")
'''
assert s.count(old)==1
s=s.replace(old,new)
# check_one reason guard
old='''        if rec["status"] in ("SOURCE_ERROR", "STRUCTURAL", "UNSOURCED"):
            return rec, rec.get("orig_span")
        try:
            paper = parse_value(text)
'''
new='''        if rec["status"] in ("SOURCE_ERROR", "STRUCTURAL", "UNSOURCED"):
            return rec, rec.get("orig_span")
        if mode in ("le", "lt", "ge", "gt") and not occ.get("reason"):
            rec["status"] = "SOURCE_ERROR"
            rec["detail"] = "round mode %s requires reason" % mode
            return rec, rec.get("orig_span")
        try:
            paper = parse_value(text)
'''
assert s.count(old)==1
s=s.replace(old,new)
old='''            ok, a1, b1 = compare(rec["computed"], paper, text, mode, occ.get("tol_rel"))
'''
new='''            ok, a1, b1 = compare(rec["computed"], paper, text, mode, occ.get("tol_rel"), occ.get("reason"))
'''
assert s.count(old)==1
s=s.replace(old,new)
# coverage
old='''    def coverage(self, results):
        rows = list(csv.DictReader(OCC_CSV.open(encoding="utf-8", newline="")))
        by_text = {}
        for r in rows:
            by_text.setdefault(r["text"], []).append(r)
        covered = set()
        for rec in results:
            span = rec.get("orig_span")
            if not span:
                continue
            for r in by_text.get(rec["text"], []):
                p = int(self.occ_pos.get(r["occ_id"], -1))
                if span[0] <= p < span[1]:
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
'''
new='''    def coverage(self, results):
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
'''
assert s.count(old)==1
s=s.replace(old,new)
# n1 count
s=s.replace('''            "n1_occurrences": len(rows),''','''            "n1_occurrences": len(self.occ_rows),''')
src.write_text(s,encoding='utf-8')
print('checker patched')
