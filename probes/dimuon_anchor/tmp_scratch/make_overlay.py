"""Build a current src overlay for local acceptance testing.

Copies the existing release build package and adds any exported package files
that the stale build lacks, applying the same rewrite build_release.py uses.
Scratch tool, not a deliverable.
"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_release", Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\release_outputs\tools\build_release.py"))
br = importlib.util.module_from_spec(spec)
spec.loader.exec_module(br)

overlay = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\src_overlay")
pkg = overlay / "dimuon_anchor"
if pkg.exists():
    shutil.rmtree(pkg)
shutil.copytree(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src\dimuon_anchor_release") / "src" / "dimuon_anchor", pkg)

added = []
for src_rel, dst_rel in br.CODE_FILES:
    if not dst_rel.startswith("src/dimuon_anchor/"):
        continue
    dst = overlay / dst_rel.replace("src/dimuon_anchor/", "dimuon_anchor/")
    if dst.exists():
        continue
    text = br.rewrite(br.read(root / src_rel), Path(dst_rel).name)
    dst.write_text(text, encoding="utf-8", newline="\n")
    added.append(dst.name)
print("added:", " ".join(added) if added else "(none)")
print("package files:", len(list(pkg.glob("*.py"))))
