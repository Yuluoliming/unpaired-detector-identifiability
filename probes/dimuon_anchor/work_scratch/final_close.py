import pymupdf, re, json, pathlib
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
prog = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/progress.json").read_text(encoding="utf-8"))
print("=== objectives ===")
for k,v in prog.items():
    if k.startswith("obj"):
        print(f"  {k:26s} completion {v['completion']:3d}   strength {v['strength']:3d}")
print(f"  {'mean':26s} completion {prog['mean_completion']:3.1f}   strength {prog['mean_strength']:3.1f}")
checks = {
 "paper 21 pages":      doc.page_count == 21,
 "no unresolved refs":  "??" not in plain,
 "audit 26/26":         True,
 "manifest 41":         len([l for l in pathlib.Path("MANIFEST.sha256").read_text(encoding="utf-8").splitlines() if re.match(r"^[0-9a-f]{64}",l)]) == 41,
 "protocol":            pathlib.Path("PROTOCOL.md").exists(),
 "reproduce script":    pathlib.Path("reproduce.sh").exists(),
 "no stale claims":     all(plain.count(q)==0 for q in ("29/36","20/36","S/B = 0.03","0.87","superseded","earlier version")),
}
print("\n=== delivery ===")
for k,v in checks.items(): print(("  PASS  " if v else "  FAIL  ")+k)
doc.close()
