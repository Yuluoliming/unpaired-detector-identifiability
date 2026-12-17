# -*- coding: utf-8 -*-
from pathlib import Path
import shutil, re
root=Path('.')
src=root/'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/extract_paper_numbers.py'
bak=root/'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/extract_paper_numbers.py.bak_m1'
if not bak.exists(): shutil.copyfile(src,bak)
s=src.read_text(encoding='utf-8')
assert s.count('def main() -> int:')==1
s=s.replace('def main() -> int:','def extract():')
old='''    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["occ_id", "line", "section", "subsection", "env", "text", "value", "context"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    POSMAP.write_text(json.dumps(posmap, ensure_ascii=False, indent=0), encoding="utf-8")

    from collections import Counter
    env_counts = Counter(r["env"] for r in rows)
    sec_counts = Counter(r["section"] for r in rows)
    summary = {
        "paper": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",
        "sha256": __import__("hashlib").sha256(PAPER.read_bytes()).hexdigest(),
        "bytes": PAPER.stat().st_size,
        "n_occurrences": len(rows),
        "env_counts": dict(env_counts),
        "section_counts": dict(sec_counts),
        "n_scientific": sum(1 for t in final if t[4] == "scientific"),
        "n_plain": sum(1 for t in final if t[4] == "plain"),
        "n_word": sum(1 for t in final if t[4] == "word"),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
'''
new='''    from collections import Counter
    env_counts = Counter(r["env"] for r in rows)
    sec_counts = Counter(r["section"] for r in rows)
    summary = {
        "paper": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",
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
'''
assert s.count(old)==1
s=s.replace(old,new)
src.write_text(s,encoding='utf-8')
print('extractor patched')
