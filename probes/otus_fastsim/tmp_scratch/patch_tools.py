
import hashlib, shutil
from pathlib import Path

up = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools")
dst = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/tools")
dst.mkdir(parents=True, exist_ok=True)
for name in ("check_paper_numbers.py", "extract_paper_numbers.py"):
    src = up / name
    target = dst / ("check_numbers.py" if name.startswith("check_") else name)
    shutil.copyfile(src, target)
    print(name, hashlib.sha256(src.read_bytes()).hexdigest(), "->", target, target.stat().st_size)

# patch extractor: paper path parameterised
p = dst / "extract_paper_numbers.py"
s = p.read_text(encoding="utf-8")
old = 'ROOT = Path(__file__).resolve().parents[2]\nPAPER = ROOT / "paper" / "main.tex"'
new = ('ROOT = Path(__file__).resolve().parents[2]\n'
       'DEFAULT_PAPER = Path(__file__).resolve().parents[1] / "tests" / "unit" / "fixtures" / "paper_snippet.tex"\n'
       'PAPER = Path(os.environ.get("OTUS_FASTSIM_PAPER", str(DEFAULT_PAPER)))')
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)

old2 = 'def extract():\n    raw = PAPER.read_text(encoding="utf-8")'
new2 = ('def extract():\n'
        '    path = Path(os.environ.get("OTUS_FASTSIM_PAPER", str(DEFAULT_PAPER)))\n'
        '    raw = path.read_text(encoding="utf-8")')
assert s.count(old2) == 1
s = s.replace(old2, new2)
p.write_text(s, encoding="utf-8")
print("patched", p)

# patch checker: header, paper default, --paper flag
c = dst / "check_numbers.py"
t = c.read_text(encoding="utf-8")
head_end = t.index('"""', t.index('"""') + 3) + 3
provenance = (
    '"""Check paper numbers against docs/paper_numbers/number_map.yaml.\n'
    '\n'
    'Copied from dimuon_anchor/code/tools/check_paper_numbers.py\n'
    '  (C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py)\n'
    '  source sha256: __CHECK_SHA__\n'
    'Path handling is parameterised for this repository; the checking logic is unchanged.\n'
    '"""'
)
t = provenance + t[head_end:]

old3 = 'PAPER = ROOT / "paper" / "main.tex"'
new3 = ('REPO_ROOT = Path(__file__).resolve().parents[1]\n'
        'DEFAULT_PAPER = REPO_ROOT / "tests" / "unit" / "fixtures" / "paper_snippet.tex"\n'
        'PAPER = Path(os.environ.get("OTUS_FASTSIM_PAPER", str(DEFAULT_PAPER)))')
assert t.count(old3) == 1
t = t.replace(old3, new3)

old4 = '    ap.add_argument("--md", default=str(DEFAULT_MD))\n    args = ap.parse_args(argv)'
new4 = ('    ap.add_argument("--md", default=str(DEFAULT_MD))\n'
        '    ap.add_argument("--paper", default=None, help="LaTeX file to check (default: fixture snippet)")\n'
        '    args = ap.parse_args(argv)\n'
        '    global PAPER\n'
        '    if args.paper:\n'
        '        PAPER = Path(args.paper)\n'
        '        os.environ["OTUS_FASTSIM_PAPER"] = str(PAPER)')
assert t.count(old4) == 1
t = t.replace(old4, new4)
c.write_text(t, encoding="utf-8")
print("patched", c)
